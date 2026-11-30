# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from __future__ import annotations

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
from tsai.basics import TSRegressor, mae, rmse
from tsai.data.core import get_ts_dls

from common.utils import log_to_file, get_full_model_path
from time_series_regression.tsai_adapter.src.training.losses import BalancedMSELoss
from time_series_regression.tsai_adapter.src.evaluation.eval_utils import compute_metrics, iter_target_metrics, prediction_scatter
from time_series_regression.tsai_adapter.src.evaluation.onnx_evaluator import onnx_eval_regression

def onnx_export(
    X,
    device,
    torch_model=None,
    model_onnx_path: str | Path = "model.onnx",
    target_opset: int = 17
):
    """Export a PyTorch model to ONNX format.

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



class TsaiRegressorTrainer:
    """Train tsai regression models and export/evaluate ONNX artifacts.

    Inputs:
        cfg: Parsed runtime configuration object.
        model: Model specification object (`TsaiModelSpec`) used to build tsai learner.
        dataloaders: Dataset dictionary containing `X`, `y`, `splits`. 

    Outputs:
        `train()` returns an ONNX Runtime `InferenceSession` over the exported
        ONNX model, with `model_path` (ONNX) and `export_path` (PKL) attributes,
        and writes artifacts/figures: PKL export, ONNX export, training curves,
        and prediction scatter.
    """

    def __init__(self, cfg, model, dataloaders):
        """Initialize the trainer with configuration, model specification, and data.

        Args:
            cfg: Parsed runtime configuration object.
            model: Either a ``TsaiModelSpec`` (fresh training) or a loaded tsai
                ``Learner`` (resume/fine-tune).
            dataloaders: Dataset dictionary containing ``"X"``, ``"y"``,
                ``"splits"``, and optional split dataloaders.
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

    def _resolve_export_path(self) -> Path:
        """Return the final PKL export path."""

        return self.model_dir / self.model_source["export_name"]

    def _resolve_onnx_path(self) -> Path:
        """Return the final ONNX export path."""

        return self.model_dir / self.model_source["onnx_name"]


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

    def _build_or_resume_learner(self, X, y, splits, callbacks):
        """Create a fresh TSRegressor learner or restore from a persisted one.

        Args:
            X: Feature array of shape ``(n_samples, n_channels, seq_len)``.
            y: Target array.
            splits: Tuple of index arrays defining the train/valid splits.
            callbacks: List of fastai callbacks to attach to the learner.

        Returns:
            TSRegressor: Configured and ready-to-train learner.
        """
        opt_func = self._resolve_opt_func()

        if self._is_loaded_learner(self.model):
            learner = self.model
            dls = get_ts_dls(X, y, splits, bs=self.cfg.training.batch_size)
            learner.dls = dls
            learner.path = self.model_dir
            learner.opt_func = opt_func
            return learner

        arch = getattr(self.model_spec, "arch", None)
        arch_params = getattr(self.model_spec, "arch_config", None) or {}
        print(f"Building new learner with arch={arch} and arch_params={arch_params}")

        # Multi-target: pre-build the model with the correct c_out so that
        # tsai's automatic custom_head injection (a functools.partial that not
        # all arches support in their constructor) is bypassed cleanly.
        # The factory lambda returns the pre-built instance and absorbs any
        # extra kwargs tsai injects (custom_head, seq_len, etc.) without
        # touching any model class. This makes ALL tsai arches support
        # multi-target regardless of whether they natively accept custom_head.
        #
        # Two-step build: try with seq_len first (most models), fall back
        # without seq_len for preset xresnet1d variants that reject it.
        if y is not None and y.ndim > 1 and y.shape[1] > 1:
            c_in_dim  = X.shape[1]
            seq_len   = X.shape[2]
            c_out_dim = y.shape[1]
            try:
                _prebuilt = arch(c_in_dim, c_out_dim, seq_len=seq_len, **arch_params)
            except TypeError:
                _prebuilt = arch(c_in_dim, c_out_dim, **arch_params)
            print(f"[INFO] : Multi-target pre-build: {type(_prebuilt).__name__}  c_out={c_out_dim}")
            arch      = lambda c_in, c_out, **kw: _prebuilt  # noqa: E731
            arch_params = {}

        loss_func = self._resolve_loss_func(y, splits)

        learner = TSRegressor(
            X,
            y,
            splits=splits,
            path=self.model_dir,
            arch=arch,
            arch_config=arch_params,
            metrics=[mae, rmse],
            cbs=callbacks,
            bs=self.cfg.training.batch_size,
            opt_func=opt_func,
            loss_func=loss_func,
        )
        return learner

    _OPT_MAP = {
        "adam": Adam,
        "sgd": SGD,
        "rmsprop": RMSProp,
        "qhadam": QHAdam,
    }

    def _resolve_loss_func(self, y: np.ndarray, splits):
        """Return BalancedMSELoss for multi-target, or None (→ default MSELossFlat) for single-target.

        For multi-target regression (``y.shape[1] >= 2``), targets often have
        different physical scales. The balanced loss normalises each target's
        squared error by its training-split variance so all targets contribute
        equally to the gradient. Predictions remain in the original physical
        units — no manual de-normalisation is needed at inference time.

        When ``None`` is returned, TSRegressor falls back to fastai's default
        ``MSELossFlat``, which flattens both tensors before computing MSE.
        """
        if y is None or y.ndim < 2 or y.shape[1] < 2:
            return None  # single target — use default MSELossFlat

        train_idx = splits[0] if splits is not None else slice(None)
        y_train = y[train_idx]
        y_std = np.std(y_train, axis=0, ddof=1).astype(np.float32)
        y_std = np.maximum(y_std, 1e-6)
        y_std_tensor = torch.tensor(y_std, dtype=torch.float32)
        loss_func = BalancedMSELoss(y_std_tensor)
        std_display = ", ".join(f"{s:.4f}" for s in y_std)
        print(f"[INFO] : Multi-target detected — using BalancedMSELoss (y_std=[{std_display}])")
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
            list: Callback instances (early stopping/model save when configured).
        """

        callbacks = []
        patience = getattr(getattr(self.cfg.training, "early_stopping", None), "patience", 0)
        self._best_model_name = None
        if patience and patience > 0:
            self._best_model_name = self.export_path.stem
            callbacks.append(EarlyStoppingCallback(monitor="mae", comp=np.less, patience=patience))
            callbacks.append(
                SaveModelCallback(monitor="mae", comp=np.less, fname=self._best_model_name, at_end=False)
            )
        return callbacks



    def _save_training_curves(self, learner) -> None:
        """Save training and validation curves as PNG.

        Args:
            learner: tsai learner with populated recorder values.

        Returns:
            None
        """

        recorder_values = getattr(learner.recorder, "values", None)
        if not recorder_values:
            return

        metric_names = [str(name) for name in learner.recorder.metric_names]
        if "train_loss" not in metric_names or "valid_loss" not in metric_names:
            return

        train_loss_idx = metric_names.index("train_loss") - 1
        valid_loss_idx = metric_names.index("valid_loss") - 1
        mae_idx = metric_names.index("mae") - 1 if "mae" in metric_names else None
        rmse_idx = metric_names.index("rmse") - 1 if "rmse" in metric_names else None

        epochs = np.arange(1, len(recorder_values) + 1)
        train_loss = [float(v[train_loss_idx]) for v in recorder_values]
        valid_loss = [float(v[valid_loss_idx]) for v in recorder_values]

        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(epochs, train_loss, label="train_loss")
        plt.plot(epochs, valid_loss, label="valid_loss")
        plt.title("Loss curves")
        plt.xlabel("Epoch")
        plt.grid(True)
        plt.legend()

        if mae_idx is not None or rmse_idx is not None:
            plt.subplot(1, 2, 2)
            if mae_idx is not None:
                plt.plot(epochs, [float(v[mae_idx]) for v in recorder_values], label="mae")
            if rmse_idx is not None:
                plt.plot(epochs, [float(v[rmse_idx]) for v in recorder_values], label="rmse")
            plt.title("Validation metrics")
            plt.xlabel("Epoch")
            plt.grid(True)
            plt.legend()

        plot_path = self.output_dir / "Training_curves.png"
        plt.tight_layout()
        plt.savefig(plot_path)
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

        # Resolve output paths now that X (and its shape) is available
        if not getattr(self.cfg.model, "input_shape", None):
            self.cfg.model.input_shape = [1, int(X.shape[1]), int(X.shape[2])]
        self.onnx_path = get_full_model_path(self.cfg, output_extension="onnx", action="training")
        self.export_path = get_full_model_path(self.cfg, output_extension="pkl", action="training")

        callbacks = self._build_callbacks()

        learner = self._build_or_resume_learner(X=X, y=y, splits=splits, callbacks=callbacks)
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


        eval_dl = self.dataloaders.get("test") if self.dataloaders.get("test") is not None  else self.dataloaders.get("valid")
        eval_name = "test" if self.dataloaders.get("test") is not None else "validation"
        eval_label = "test_set" if eval_name == "test" else "valid_set"
        tsai_eval = learner.validate(dl=eval_dl)
        preds, targs = learner.get_preds(dl=eval_dl)
        preds_np = preds.numpy()
        targs_np = targs.numpy()
        tsai_regression_metrics = compute_metrics(preds_np, targs_np)
        tsai_metrics = {
            "loss": float(tsai_eval[0]),
            **tsai_regression_metrics,
        }
        mlflow.log_metric(f"tsai_{eval_name}_loss", tsai_metrics["loss"])
        mlflow.log_metric(f"tsai_{eval_name}_mae", tsai_metrics["mae"])
        mlflow.log_metric(f"tsai_{eval_name}_rmse", tsai_metrics["rmse"])
        mlflow.log_metric(f"tsai_{eval_name}_r_squared", tsai_metrics["r_squared"])
        for target_index, mae_value, rmse_value, r_squared_value in iter_target_metrics(tsai_regression_metrics):
            mlflow.log_metric(f"tsai_{eval_name}_target_{target_index}_mae", mae_value)
            mlflow.log_metric(f"tsai_{eval_name}_target_{target_index}_rmse", rmse_value)
            mlflow.log_metric(f"tsai_{eval_name}_target_{target_index}_r_squared", r_squared_value)
        prediction_scatter(scatter_path=self.output_dir, preds_np=preds_np, targs_np=targs_np, split_name=eval_name)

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
        onnx_regression_metrics, onnx_preds_np, onnx_targs_np = onnx_eval_regression(
            dataloader=eval_dl,
            model_onnx_path=str(self.onnx_path),
        )

        onnx_metrics = {
            "mae": float(onnx_regression_metrics["mae"]),
            "rmse": float(onnx_regression_metrics["rmse"]),
            "r_squared": float(onnx_regression_metrics["r_squared"]),
        }
        mlflow.log_metric(f"float_{eval_name}_mae", onnx_metrics["mae"])
        mlflow.log_metric(f"float_{eval_name}_rmse", onnx_metrics["rmse"])
        mlflow.log_metric(f"float_{eval_name}_r_squared", onnx_metrics["r_squared"])
        for target_index, mae_value, rmse_value, r_squared_value in iter_target_metrics(onnx_regression_metrics):
            mlflow.log_metric(f"float_{eval_name}_target_{target_index}_mae", mae_value)
            mlflow.log_metric(f"float_{eval_name}_target_{target_index}_rmse", rmse_value)
            mlflow.log_metric(f"float_{eval_name}_target_{target_index}_r_squared", r_squared_value)
        print(
            f"[INFO] : tsai performance ({eval_name}) - "
            f"loss={tsai_metrics['loss']:.6f}, mae={tsai_metrics['mae']:.6f}, rmse={tsai_metrics['rmse']:.6f}, "
            f"r_squared={tsai_metrics['r_squared']:.6f}"
        )
        for i, mae_v, rmse_v, r2_v in iter_target_metrics(tsai_regression_metrics):
            print(f"[INFO] : tsai {eval_name} target_{i} MAE: {mae_v:.4f}, RMSE: {rmse_v:.4f}, R^2: {r2_v:.4f}")
        print(
            f"[INFO] : Float ONNX performance ({eval_name}) - "
            f"mae={onnx_metrics['mae']:.6f}, rmse={onnx_metrics['rmse']:.6f}, "
            f"r_squared={onnx_metrics['r_squared']:.6f}"
        )
        for i, mae_v, rmse_v, r2_v in iter_target_metrics(onnx_regression_metrics):
            print(f"[INFO] : Float ONNX {eval_name} target_{i} MAE: {mae_v:.4f}, RMSE: {rmse_v:.4f}, R^2: {r2_v:.4f}")
        print(
            f"[INFO] : Difference tsai vs ONNX ({eval_name}) - "
            f"mae_diff={onnx_metrics['mae'] - tsai_metrics['mae']:.6f}, "
            f"rmse_diff={onnx_metrics['rmse'] - tsai_metrics['rmse']:.6f}, "
            f"r_squared_diff={onnx_metrics['r_squared'] - tsai_metrics['r_squared']:.6f}"
        )
        log_to_file(self.cfg.output_dir, f"Tsai model {eval_label}:")
        log_to_file(self.cfg.output_dir, f"Loss of tsai model : {tsai_metrics['loss']:.6f}")
        log_to_file(self.cfg.output_dir, f"MAE of tsai model : {tsai_metrics['mae']:.6f}")
        log_to_file(self.cfg.output_dir, f"RMSE of tsai model : {tsai_metrics['rmse']:.6f}")
        log_to_file(self.cfg.output_dir, f"R_squared of tsai model : {tsai_metrics['r_squared']:.6f}")
        for i, mae_v, rmse_v, r2_v in iter_target_metrics(tsai_regression_metrics):
            log_to_file(self.cfg.output_dir, f"tsai target_{i} MAE: {mae_v:.6f}, RMSE: {rmse_v:.6f}, R_squared: {r2_v:.6f}")
        log_to_file(self.cfg.output_dir, f"ONNX Float model {eval_label}:")
        log_to_file(self.cfg.output_dir, f"MAE of Float ONNX model : {onnx_metrics['mae']:.6f}")
        log_to_file(self.cfg.output_dir, f"RMSE of Float ONNX model : {onnx_metrics['rmse']:.6f}")
        log_to_file(self.cfg.output_dir, f"R_squared of Float ONNX model : {onnx_metrics['r_squared']:.6f}")
        for i, mae_v, rmse_v, r2_v in iter_target_metrics(onnx_regression_metrics):
            log_to_file(self.cfg.output_dir, f"Float ONNX target_{i} MAE: {mae_v:.6f}, RMSE: {rmse_v:.6f}, R_squared: {r2_v:.6f}")

        self.cfg.model.model_path = str(self.onnx_path)
        setattr(learner, "model_path", str(self.onnx_path))
        setattr(learner, "export_path", str(self.export_path))
        if getattr(self.cfg.model, "model_name", None):
            mlflow.log_param("trained_model_name", self.cfg.model.model_name)
        mlflow.log_param("trained_model_path", str(self.onnx_path))
        mlflow.log_param("trained_model_export_path", str(self.export_path))
        log_to_file(self.cfg.output_dir, f"Trained model path : {self.onnx_path}")
        log_to_file(self.cfg.output_dir, f"Trained model export path : {self.export_path}")
        mlflow.log_artifact(str(self.export_path))
        mlflow.log_artifact(str(self.onnx_path))

        # Downstream quantization and evaluation consume the exported ONNX model.
        onnx_model = onnxruntime.InferenceSession(str(self.onnx_path))
        setattr(onnx_model, "model_path", str(self.onnx_path))
        setattr(onnx_model, "export_path", str(self.export_path))
        return onnx_model
