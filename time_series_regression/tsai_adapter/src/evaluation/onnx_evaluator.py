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
from pathlib import Path
from common.evaluation import model_is_quantized
from common.utils import ai_runner_interp, ai_interp_input_quant, ai_interp_outputs_dequant, log_to_file
from time_series_regression.tsai_adapter.src.evaluation.eval_utils import compute_metrics, iter_target_metrics, prediction_scatter
from time_series_regression.tsai_adapter.src.utils import ai_runner_invoke

def onnx_eval_regression(dataloader=None, model_onnx_path=None, target="host", ai_runner_interpreter=None):
    """Evaluate an ONNX regression model on a dataloader, on host or on-target/emulated.

    Args:
        dataloader: Iterable returning `(xb, yb)` batches.
        model_onnx_path: Path to the exported ONNX model.
        target: Evaluation target (`host`, `stedgeai_host`, `stedgeai_n6`, `stedgeai_h7p`).
        ai_runner_interpreter: AI runner interpreter, required when `target != "host"`.

    Returns:
        tuple: `(metrics, preds, targets)`.
    """

    preds, targets = [], []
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
                preds.append(outputs[0])
                targets.append(yb_np[i : i + 1])
    elif target in ("stedgeai_host", "stedgeai_n6", "stedgeai_h7p"):
        for xb, yb in dataloader:
            xb_np = xb.cpu().numpy().astype(np.float32, copy=False)
            yb_np = yb.cpu().numpy()
            for i in range(xb_np.shape[0]):
                sample_proc = ai_interp_input_quant(ai_runner_interpreter, xb_np[i : i + 1], '.onnx')
                raw_out = ai_runner_invoke(sample_proc, ai_runner_interpreter)
                preds.append(ai_interp_outputs_dequant(ai_runner_interpreter, [raw_out])[0])
                targets.append(yb_np[i : i + 1])
    else:
        raise ValueError(f"\nUnsupported evaluation target: {target}")

    preds = np.concatenate(preds, axis=0)
    targets = np.concatenate(targets, axis=0)
    metrics = compute_metrics(preds, targets)
    return metrics, preds, targets

class TsaiOnnxRegressionEvaluator:
    """Evaluate exported ONNX models for TSR.

    Inputs:
        cfg: Parsed runtime configuration.
        model: Optional ONNX session (not required because path-based loading is supported).
        dataloaders: Dataset dictionary containing `dls` with train/valid/test splits.

    Outputs:
        `evaluate()` logs `float_<split>_*` or `quant_<split>_*` metrics (mae, rmse, r_squared)
        to MLflow and the run log, depending on whether the ONNX model is quantized.
    """

    def __init__(self, cfg=None, model=None, dataloaders=None):
        """Initialize the ONNX regression evaluator.

        Args:
            cfg: Parsed runtime configuration.
            model: Optional model object carrying a ``model_path`` attribute
                (set by the trainer in chain modes).
            dataloaders: Dataset dictionary with ``"test"`` and/or ``"valid"`` keys.
        """
        self.cfg = cfg
        self.model = model
        self.dataloaders = dataloaders

    def _resolve_eval_dl(self):
        """Resolve evaluation dataloader and split name.

        Returns:
            tuple: Dataset, label ("test" or "validation") and the dataset object.
        """

        if self.dataloaders.get("test") is not None:
            return self.dataloaders.get("test"), "test"
        if self.dataloaders.get("valid") is not None:
            return self.dataloaders.get("valid"), "validation"
        raise ValueError("No evaluation dataloader available: both 'test' and 'valid' are None.")

    def _get_target(self) -> str:
        """
        Retrieves the evaluation target from the configuration.
        """
        if self.cfg.evaluation and self.cfg.evaluation.target:
            return self.cfg.evaluation.target
        return "host"

    def _get_ai_runner_interpreter(self, target: str):
        """
        Retrieves the AI runner interpreter for the specified target ('host' returns None).
        """
        name_model = os.path.basename(self.cfg.model.model_path)
        return ai_runner_interp(target, name_model)

    def evaluate(self):
        """Run ONNX Runtime evaluation on the selected split.

        Resolves the best available dataloader (test preferred over valid),
        runs inference, prints aggregate and per-target metrics, saves a
        scatter plot, and logs all results to MLflow and the run log file.

        Returns:
            None
        """
        eval_dl, eval_name = self._resolve_eval_dl()

        model_path = getattr(self.model, 'model_path', None)
        target = self._get_target()
        ai_runner_interpreter = self._get_ai_runner_interpreter(target) if target != "host" else None
        metrics, preds_np, targs_np = onnx_eval_regression(
            dataloader=eval_dl,
            model_onnx_path=model_path,
            target=target,
            ai_runner_interpreter=ai_runner_interpreter,
        )

        model_type = "Quantized" if model_is_quantized(model_path) else "Float"
        prefix = "quant" if model_type == "Quantized" else "float"

        mlflow.log_metric(f"{prefix}_{eval_name}_mae", metrics["mae"])
        mlflow.log_metric(f"{prefix}_{eval_name}_rmse", metrics["rmse"])
        mlflow.log_metric(f"{prefix}_{eval_name}_r_squared", metrics["r_squared"])
        for target_index, mae_value, rmse_value, r_squared_value in iter_target_metrics(metrics):
            mlflow.log_metric(f"{prefix}_{eval_name}_target_{target_index}_mae", mae_value)
            mlflow.log_metric(f"{prefix}_{eval_name}_target_{target_index}_rmse", rmse_value)
            mlflow.log_metric(f"{prefix}_{eval_name}_target_{target_index}_r_squared", r_squared_value)
        mlflow.log_param("onnx_eval_split", eval_name)
        print(f"ONNX {model_type} {eval_name} MAE: {metrics['mae']:.4f}")
        print(f"ONNX {model_type} {eval_name} RMSE: {metrics['rmse']:.4f}")
        print(f"ONNX {model_type} {eval_name} R^2: {metrics['r_squared']:.4f}")
        for target_index, mae_value, rmse_value, r_squared_value in iter_target_metrics(metrics):
            print(
                f"ONNX {model_type} {eval_name} target_{target_index} MAE: {mae_value:.4f}, "
                f"RMSE: {rmse_value:.4f}, R^2: {r_squared_value:.4f}"
            )
        prediction_scatter(scatter_path= Path(self.cfg.output_dir), preds_np=preds_np, targs_np=targs_np, split_name=eval_name)
        log_to_file(self.cfg.output_dir, f"ONNX {model_type} model {eval_name}:")
        log_to_file(self.cfg.output_dir, f"MAE of {model_type} ONNX model : {metrics['mae']:.6f}")
        log_to_file(self.cfg.output_dir, f"RMSE of {model_type} ONNX model : {metrics['rmse']:.6f}")
        log_to_file(self.cfg.output_dir, f"R_squared of {model_type} ONNX model : {metrics['r_squared']:.6f}")
        for target_index, mae_value, rmse_value, r_squared_value in iter_target_metrics(metrics):
            log_to_file(
                self.cfg.output_dir,
                f"Target {target_index} metrics of {model_type} ONNX model : MAE={mae_value:.6f}, RMSE={rmse_value:.6f}, R_squared={r_squared_value:.6f}",
            )
        return metrics
    