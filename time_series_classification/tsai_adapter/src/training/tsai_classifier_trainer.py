# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from __future__ import annotations

import json
from pathlib import Path
import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import mlflow
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime
import torch
from fastai.callback.tracker import EarlyStoppingCallback, SaveModelCallback
from fastai.optimizer import Adam, SGD, RMSProp, QHAdam
from tsai.basics import TSClassifier, accuracy
from tsai.data.core import get_ts_dls

from common.utils import log_to_file, get_full_model_path
from time_series_classification.tsai_adapter.src.training.losses import build_loss_func
from time_series_classification.tsai_adapter.src.evaluation.eval_utils import (
    compute_metrics,
    log_metrics_to_file,
    log_metrics_to_mlflow,
    plot_confusion_matrix,
    print_metrics,
)
from time_series_classification.tsai_adapter.src.evaluation.onnx_evaluator import onnx_eval_classification


def onnx_export(
    X,
    device,
    torch_model=None,
    model_onnx_path: str | Path = "model.onnx",
    target_opset: int = 17
):
    """Export a PyTorch model to ONNX format (the model outputs class logits).

    Args:
        X: Input feature array used to derive the dummy input shape.
        device: PyTorch device string (e.g. ``"cpu"`` or ``"cuda"``).
        torch_model: PyTorch ``nn.Module`` to export.
        model_onnx_path: Destination path for the exported ONNX file.
        target_opset: ONNX opset version to target.

    Returns:
        None

    Raises:
        RuntimeError: If the ONNX export fails.
    """
    print("Exporting to ONNX...")
    model_onnx_path = Path(model_onnx_path)
    dummy_input = torch.randn(1, X.shape[1], X.shape[2], device=device)
    torch_model.eval()

    try:
        torch.onnx.export(
            torch_model,
            dummy_input,
            model_onnx_path,
            input_names=["input"],
            output_names=["output"],
            opset_version=int(target_opset),
            do_constant_folding=True,
        )
    except Exception as exc:
        raise RuntimeError(f"Error exporting onnx: {type(exc).__name__}: {exc}")


class TsaiClassifierTrainer:
    """Train tsai classification models and export/evaluate ONNX artifacts.

    Inputs:
        cfg: Parsed runtime configuration object.
        model: Model specification object (`TsaiModelSpec`) used to build the tsai learner,
            or a loaded tsai learner (resume / fine-tune).
        dataloaders: Dataset dictionary containing `X`, `y`, `splits` and `classes`.

    Outputs:
        `train()` returns an ONNX Runtime `InferenceSession` over the exported
        ONNX model, with `model_path` and `export_path` attributes, and writes artifacts/figures:
        PKL export, ONNX export, class list, training curves and confusion matrix.
    """

    def __init__(self, cfg, model, dataloaders):
        """Initialize the trainer with configuration, model specification, and data.

        Args:
            cfg: Parsed runtime configuration object.
            model: Either a ``TsaiModelSpec`` (fresh training) or a loaded tsai ``Learner``.
            dataloaders: Dataset dictionary containing ``"X"``, ``"y"``, ``"splits"``,
                ``"classes"`` and optional split dataloaders.
        """
        self.cfg = cfg
        self.model = model
        self.dataloaders = dataloaders
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.output_dir = Path(cfg.output_dir)
        self.model_spec = None if self._is_loaded_learner(model) else model
        self.model_source = self._resolve_model_source()
        self.model_dir = self._resolve_model_dir()
        self.export_path = None  # resolved in train() after X is known
        self.onnx_path = None    # resolved in train() after X is known
        self.model_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _is_loaded_learner(model) -> bool:
        """Return True when the provided object is a persisted tsai learner."""

        return hasattr(model, "fit_one_cycle") and hasattr(model, "export") and hasattr(model, "model")

    def _resolve_model_source(self) -> dict:
        """Resolve user-visible model source information and deterministic artifact names."""

        model_name = getattr(self.cfg.model, "model_name", None)
        model_path = getattr(self.cfg.model, "model_path", None)
        if model_name:
            resolved_name = str(model_name).lower()
            return {
                "type": "model_name",
                "display": resolved_name,
                "dir_name": resolved_name,
                "export_name": f"{resolved_name}_export.pkl",
                "onnx_name": f"{resolved_name}.onnx",
            }
        source_path = Path(str(model_path))
        return {
            "type": "model_path",
            "display": str(source_path),
            "dir_name": None,
            "export_name": "best_model.pkl",
            "onnx_name": "best_model.onnx",
        }

    def _resolve_model_dir(self) -> Path:
        """Resolve where training artifacts are saved."""

        base_dir = self.output_dir / self.cfg.general.saved_models_dir
        if self.model_source["dir_name"]:
            return base_dir / self.model_source["dir_name"]
        return base_dir

    def _log_last_epoch_history(self, learner) -> int:
        """Persist the last recorder row similarly to the TensorFlow training flow."""

        recorder_values = getattr(learner.recorder, "values", None)
        metric_names = getattr(learner.recorder, "metric_names", None)
        if not recorder_values or not metric_names:
            return 0

        names = [str(name) for name in metric_names]
        values = [float(value) for value in recorder_values[-1]]
        log_to_file(self.cfg.output_dir, f"The last epoch history :\n{names}\n{values}")
        return len(recorder_values)

    @staticmethod
    def _drop_last(n_train: int, batch_size: int) -> bool:
        """Drop the incomplete last training batch only when the training set holds at least one full batch.

        Avoids empty epochs on small datasets while keeping a single-sample last batch (which breaks
        batch normalization) out of larger ones.
        """
        return n_train >= batch_size

    @staticmethod
    def _resolve_batch_sizes(X, y, splits, vocab, batch_size: int, drop_last: bool) -> list:
        """Return ``[train_bs, valid_bs]`` for the tsai dataloaders.

        For some validation-set sizes (e.g. 65 to 127 samples with ``batch_size=64``) tsai's validation
        loader yields an empty batch and skips samples. The loader is probed and, when it is not
        consistent with the split, the whole validation split is used as a single batch instead.
        """
        dls = get_ts_dls(X, y, splits, bs=batch_size, vocab=vocab, drop_last=drop_last)
        sizes = [len(xb) for xb, _ in dls.valid]
        if sum(sizes) == len(splits[1]) and 0 not in sizes:
            return [batch_size, batch_size]
        print(
            f"[WARN] : tsai validation dataloader is inconsistent for {len(splits[1])} samples with "
            f"batch_size={batch_size}; using a single validation batch."
        )
        return [batch_size, len(splits[1])]

    def _build_or_resume_learner(self, X, y, splits, classes, callbacks):
        """Create a fresh TSClassifier learner or restore from a persisted one.

        Args:
            X: Feature array of shape ``(n_samples, n_channels, seq_len)``.
            y: Encoded class ids of shape ``(n_samples,)``.
            splits: Tuple of index arrays defining the train/valid splits.
            classes: Ordered class labels (their number is the model output width).
            callbacks: List of fastai callbacks to attach to the learner.

        Returns:
            TSClassifier: Configured and ready-to-train learner.
        """
        opt_func = self._resolve_opt_func()
        n_classes = len(classes)
        vocab = list(range(n_classes))
        batch_size = self.cfg.training.batch_size
        drop_last = self._drop_last(len(splits[0]), batch_size)
        batch_sizes = self._resolve_batch_sizes(X, y, splits, vocab, batch_size, drop_last)
        loss_func = self._resolve_loss_func(y, splits, n_classes)

        if self._is_loaded_learner(self.model):
            learner = self.model
            learner.dls = get_ts_dls(X, y, splits, bs=batch_sizes, vocab=vocab, drop_last=drop_last)
            learner.path = self.model_dir
            learner.opt_func = opt_func
            learner.loss_func = loss_func
            return learner

        arch = getattr(self.model_spec, "arch", None)
        arch_params = getattr(self.model_spec, "arch_config", None) or {}
        print(f"Building new learner with arch={arch}, arch_params={arch_params} and {n_classes} classes")

        return TSClassifier(
            X,
            y,
            splits=splits,
            path=self.model_dir,
            arch=arch,
            arch_config=arch_params,
            vocab=vocab,
            metrics=[accuracy],
            cbs=callbacks,
            bs=batch_sizes,
            drop_last=drop_last,
            opt_func=opt_func,
            loss_func=loss_func,
        )

    _OPT_MAP = {
        "adam": Adam,
        "sgd": SGD,
        "rmsprop": RMSProp,
        "qhadam": QHAdam,
    }

    def _resolve_loss_func(self, y: np.ndarray, splits, n_classes: int):
        """Build the classification loss from ``cfg.training.loss`` / ``cfg.training.label_smoothing``.

        ``cross_entropy`` is the standard multi-class loss on integer class ids;
        ``weighted_cross_entropy`` weights each class by the inverse of its frequency in the
        training split, which compensates class imbalance.
        """
        loss_name = getattr(self.cfg.training, "loss", None) or "cross_entropy"
        label_smoothing = float(getattr(self.cfg.training, "label_smoothing", 0.0) or 0.0)
        loss_func = build_loss_func(loss_name, y[splits[0]], n_classes, label_smoothing)
        print(f"[INFO] : Using loss {loss_func}")
        return loss_func

    def _resolve_opt_func(self):
        """Return the fastai optimizer function matching ``cfg.training.optimizer_name``."""
        optimizer_name = getattr(self.cfg.training, "optimizer_name", "Adam")
        opt_func = self._OPT_MAP.get(str(optimizer_name).lower())
        if opt_func is None:
            print(f"[WARN] : Unknown optimizer '{optimizer_name}'. Falling back to Adam.")
            return Adam
        return opt_func

    def _build_callbacks(self):
        """Build fastai callbacks from training config.

        Returns:
            list: Callback instances (early stopping/model save when configured). The monitored
                quantity is ``training.early_stopping.monitor`` (``valid_loss`` or ``accuracy``).
        """

        callbacks = []
        early_stopping = getattr(self.cfg.training, "early_stopping", None)
        patience = getattr(early_stopping, "patience", 0)
        monitor = getattr(early_stopping, "monitor", None) or "valid_loss"
        comp = np.greater if monitor == "accuracy" else np.less
        self._best_model_name = None
        if patience and patience > 0:
            self._best_model_name = self.export_path.stem
            callbacks.append(EarlyStoppingCallback(monitor=monitor, comp=comp, patience=patience))
            callbacks.append(
                SaveModelCallback(monitor=monitor, comp=comp, fname=self._best_model_name, at_end=False)
            )
        return callbacks

    def _save_training_curves(self, learner) -> None:
        """Save training and validation loss / accuracy curves as PNG."""

        recorder_values = getattr(learner.recorder, "values", None)
        if not recorder_values:
            return

        metric_names = [str(name) for name in learner.recorder.metric_names]
        if "train_loss" not in metric_names or "valid_loss" not in metric_names:
            return

        train_loss_idx = metric_names.index("train_loss") - 1
        valid_loss_idx = metric_names.index("valid_loss") - 1
        accuracy_idx = metric_names.index("accuracy") - 1 if "accuracy" in metric_names else None

        epochs = np.arange(1, len(recorder_values) + 1)
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(epochs, [float(v[train_loss_idx]) for v in recorder_values], label="train_loss")
        plt.plot(epochs, [float(v[valid_loss_idx]) for v in recorder_values], label="valid_loss")
        plt.title("Loss curves (cross-entropy)")
        plt.xlabel("Epoch")
        plt.grid(True)
        plt.legend()

        if accuracy_idx is not None:
            plt.subplot(1, 2, 2)
            plt.plot(epochs, [float(v[accuracy_idx]) for v in recorder_values], label="valid_accuracy")
            plt.title("Validation accuracy")
            plt.xlabel("Epoch")
            plt.grid(True)
            plt.legend()

        plt.tight_layout()
        plt.savefig(self.output_dir / "Training_curves.png")
        plt.close()

    def train(self):
        """Run the full training/export/evaluation pipeline.

        Returns:
            onnxruntime.InferenceSession: Session over the exported ONNX model,
            with `model_path` (ONNX) and `export_path` (PKL) attributes.
        """

        X = self.dataloaders.get("X")
        y = self.dataloaders.get("y")
        splits = self.dataloaders.get("splits")
        classes = list(self.dataloaders.get("classes"))
        if X is None or y is None or not len(splits):
            raise ValueError("Training requires both a training and a validation split.")

        # Resolve output paths now that X (and its shape) is available
        if not getattr(self.cfg.model, "input_shape", None):
            self.cfg.model.input_shape = [1, int(X.shape[1]), int(X.shape[2])]
        # Name the model after the user's dataset: `dataset.dataset_name` holds the data-loader key
        # (tsai_ucr/tsai_npz/tsai_csv), while the user's name is kept in `dataset.dataset_id`.
        loader_key = self.cfg.dataset.dataset_name
        dataset_id = getattr(self.cfg.dataset, "dataset_id", None)
        if dataset_id and dataset_id != "<unnamed>":
            self.cfg.dataset.dataset_name = dataset_id
        try:
            self.onnx_path = get_full_model_path(self.cfg, output_extension="onnx", action="training")
            self.export_path = get_full_model_path(self.cfg, output_extension="pkl", action="training")
        finally:
            self.cfg.dataset.dataset_name = loader_key

        callbacks = self._build_callbacks()

        learner = self._build_or_resume_learner(X=X, y=y, splits=splits, classes=classes, callbacks=callbacks)
        learner.model.to(self.device)
        print(learner.summary())
        learner.fit_one_cycle(
            self.cfg.training.epochs,
            lr_max=self.cfg.training.learning_rate,
            wd=self.cfg.training.weight_decay,
        )

        if self._best_model_name:
            try:
                learner.load(self._best_model_name)
                print(f"[INFO] : Reloaded best checkpoint `{self._best_model_name}` before export/evaluation.")
            except Exception as exc:
                print(f"[WARN] : Unable to reload best checkpoint `{self._best_model_name}`: {exc}")

        self._save_training_curves(learner)
        self._log_last_epoch_history(learner)

        eval_dl = self.dataloaders.get("test") if self.dataloaders.get("test") is not None else self.dataloaders.get("valid")
        eval_name = "test" if self.dataloaders.get("test") is not None else "validation"
        eval_label = "test_set" if eval_name == "test" else "valid_set"
        probs, targs = learner.get_preds(dl=eval_dl)
        tsai_metrics = compute_metrics(probs.numpy(), targs.numpy())
        log_metrics_to_mlflow(f"tsai_{eval_name}", tsai_metrics)
        plot_confusion_matrix(self.output_dir, tsai_metrics, eval_name, classes)

        # Update learner.path to the standardized export directory before the PKL export.
        learner.path = self.export_path.parent
        learner.export(fname=self.export_path.name)

        onnx_export(
            X,
            self.device,
            torch_model=learner.model,
            model_onnx_path=str(self.onnx_path),
            target_opset=17
        )
        onnx_metrics, _, _ = onnx_eval_classification(
            dataloader=eval_dl,
            model_onnx_path=str(self.onnx_path),
        )
        log_metrics_to_mlflow(f"float_{eval_name}", onnx_metrics)

        print_metrics(f"[INFO] : tsai performance ({eval_name}) -", tsai_metrics, classes)
        print_metrics(f"[INFO] : Float ONNX performance ({eval_name}) -", onnx_metrics, classes)
        print(
            f"[INFO] : Difference tsai vs ONNX ({eval_name}) - "
            f"accuracy_diff={onnx_metrics['accuracy'] - tsai_metrics['accuracy']:.6f}, "
            f"f1_macro_diff={onnx_metrics['f1_macro'] - tsai_metrics['f1_macro']:.6f}, "
            f"loss_diff={onnx_metrics['loss'] - tsai_metrics['loss']:.6f}"
        )
        log_to_file(self.cfg.output_dir, f"Tsai model {eval_label}:")
        log_metrics_to_file(self.cfg.output_dir, "tsai model", tsai_metrics, classes)
        log_to_file(self.cfg.output_dir, f"ONNX Float model {eval_label}:")
        log_metrics_to_file(self.cfg.output_dir, "Float ONNX model", onnx_metrics, classes)

        class_names_path = Path(self.onnx_path).parent / "class_names.json"
        class_names_path.write_text(json.dumps(classes, indent=2))
        log_to_file(self.cfg.output_dir, f"Class names (index = class id) : {classes}")

        self.cfg.model.model_path = str(self.onnx_path)
        setattr(learner, "model_path", str(self.onnx_path))
        setattr(learner, "export_path", str(self.export_path))
        if getattr(self.cfg.model, "model_name", None):
            mlflow.log_param("trained_model_name", self.cfg.model.model_name)
        mlflow.log_param("trained_model_path", str(self.onnx_path))
        mlflow.log_param("trained_model_export_path", str(self.export_path))
        mlflow.log_param("num_classes", len(classes))
        log_to_file(self.cfg.output_dir, f"Trained model path : {self.onnx_path}")
        log_to_file(self.cfg.output_dir, f"Trained model export path : {self.export_path}")
        mlflow.log_artifact(str(self.export_path))
        mlflow.log_artifact(str(self.onnx_path))
        mlflow.log_artifact(str(class_names_path))

        # Downstream quantization and evaluation consume the exported ONNX model.
        onnx_model = onnxruntime.InferenceSession(str(self.onnx_path))
        setattr(onnx_model, "model_path", str(self.onnx_path))
        setattr(onnx_model, "export_path", str(self.export_path))
        return onnx_model
