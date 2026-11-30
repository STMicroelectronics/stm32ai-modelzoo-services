# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import numpy as np
import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import mlflow
import onnxruntime as ort
from common.evaluation import model_is_quantized
from common.utils import ai_runner_interp, ai_interp_input_quant, ai_interp_outputs_dequant, log_to_file
from time_series_classification.tsai_adapter.src.evaluation.eval_utils import (
    compute_metrics,
    log_metrics_to_file,
    log_metrics_to_mlflow,
    plot_confusion_matrix,
    print_metrics,
    softmax,
)
from time_series_classification.tsai_adapter.src.utils import ai_runner_invoke


def onnx_eval_classification(dataloader=None, model_onnx_path=None, target="host", ai_runner_interpreter=None):
    """Evaluate an ONNX classification model on a dataloader, on host or on-target/emulated.

    The model is expected to output class logits of shape ``(1, num_classes)``; they are
    converted to probabilities with a softmax before computing the metrics.

    Args:
        dataloader: Iterable returning `(xb, yb)` batches (``yb`` = integer class ids).
        model_onnx_path: Path to the exported ONNX model.
        target: Evaluation target (`host`, `stedgeai_host`, `stedgeai_n6`, `stedgeai_h7p`).
        ai_runner_interpreter: AI runner interpreter, required when `target != "host"`.

    Returns:
        tuple: `(metrics, probabilities, targets)`.
    """

    logits, targets = [], []
    if target == "host":
        session = ort.InferenceSession(
            str(model_onnx_path),
            providers=[p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                       if p in ort.get_available_providers()],
        )
        input_name = session.get_inputs()[0].name

        for xb, yb in dataloader:
            xb_np = xb.cpu().numpy().astype(np.float32, copy=False)
            yb_np = yb.cpu().numpy()
            for i in range(xb_np.shape[0]):
                outputs = session.run(None, {input_name: xb_np[i : i + 1]})
                logits.append(np.asarray(outputs[0]).reshape(1, -1))
                targets.append(yb_np[i : i + 1])
    elif target in ("stedgeai_host", "stedgeai_n6", "stedgeai_h7p"):
        for xb, yb in dataloader:
            xb_np = xb.cpu().numpy().astype(np.float32, copy=False)
            yb_np = yb.cpu().numpy()
            for i in range(xb_np.shape[0]):
                sample_proc = ai_interp_input_quant(ai_runner_interpreter, xb_np[i : i + 1], '.onnx')
                raw_out = ai_runner_invoke(sample_proc, ai_runner_interpreter)
                logits.append(np.asarray(ai_interp_outputs_dequant(ai_runner_interpreter, [raw_out])[0]).reshape(1, -1))
                targets.append(yb_np[i : i + 1])
    else:
        raise ValueError(f"\nUnsupported evaluation target: {target}")

    probs = softmax(np.concatenate(logits, axis=0))
    targets = np.concatenate(targets, axis=0)
    metrics = compute_metrics(probs, targets)
    return metrics, probs, targets


class TsaiOnnxClassificationEvaluator:
    """Evaluate exported ONNX models for TSC.

    Inputs:
        cfg: Parsed runtime configuration.
        model: Model object carrying a ``model_path`` attribute (ONNX session or trained learner).
        dataloaders: Dataset dictionary with ``"test"``/``"valid"`` dataloaders and the ``"classes"`` list.

    Outputs:
        `evaluate()` logs `float_<split>_*` or `quant_<split>_*` classification metrics
        (accuracy, balanced accuracy, macro/weighted precision/recall/F1, loss, per-class F1)
        to MLflow and the run log, and saves the confusion matrix.
    """

    def __init__(self, cfg=None, model=None, dataloaders=None):
        """Initialize the ONNX classification evaluator.

        Args:
            cfg: Parsed runtime configuration.
            model: Model object carrying a ``model_path`` attribute.
            dataloaders: Dataset dictionary with ``"test"`` and/or ``"valid"`` keys.
        """
        self.cfg = cfg
        self.model = model
        self.dataloaders = dataloaders

    def _resolve_eval_dl(self):
        """Resolve evaluation dataloader and split name ("test" preferred over "validation")."""

        if self.dataloaders.get("test") is not None:
            return self.dataloaders.get("test"), "test"
        if self.dataloaders.get("valid") is not None:
            return self.dataloaders.get("valid"), "validation"
        raise ValueError("No evaluation dataloader available: both 'test' and 'valid' are None.")

    def _get_target(self) -> str:
        """Retrieves the evaluation target from the configuration."""
        if self.cfg.evaluation and self.cfg.evaluation.target:
            return self.cfg.evaluation.target
        return "host"

    def _get_ai_runner_interpreter(self, target: str):
        """Retrieves the AI runner interpreter for the specified target ('host' returns None)."""
        name_model = os.path.basename(self.cfg.model.model_path)
        return ai_runner_interp(target, name_model)

    def evaluate(self):
        """Run ONNX evaluation on the selected split and log the classification metrics.

        Returns:
            dict: Classification metrics plus the evaluated ``"split"``.
        """
        eval_dl, eval_name = self._resolve_eval_dl()
        class_names = self.dataloaders.get("classes")

        model_path = getattr(self.model, 'model_path', None)
        target = self._get_target()
        ai_runner_interpreter = self._get_ai_runner_interpreter(target) if target != "host" else None
        metrics, _, _ = onnx_eval_classification(
            dataloader=eval_dl,
            model_onnx_path=model_path,
            target=target,
            ai_runner_interpreter=ai_runner_interpreter,
        )

        model_type = "Quantized" if model_is_quantized(model_path) else "Float"
        prefix = "quant" if model_type == "Quantized" else "float"

        log_metrics_to_mlflow(f"{prefix}_{eval_name}", metrics)
        mlflow.log_param("onnx_eval_split", eval_name)
        print_metrics(f"ONNX {model_type} {eval_name}", metrics, class_names)
        if model_type == "Quantized":
            # Separate file: otherwise it overwrites the float confusion matrix saved by the training step.
            plot_confusion_matrix(
                self.cfg.output_dir, metrics, f"{eval_name}, quantized", class_names,
                file_name="Confusion_matrix_quantized.png",
            )
        else:
            plot_confusion_matrix(self.cfg.output_dir, metrics, eval_name, class_names)
        log_to_file(self.cfg.output_dir, f"ONNX {model_type} model {eval_name}:")
        log_metrics_to_file(self.cfg.output_dir, f"{model_type} ONNX model", metrics, class_names)
        return {**metrics, "split": eval_name}
