# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from pathlib import Path

from hydra.core.hydra_config import HydraConfig
import numpy as np
import mlflow
import torch
from tqdm import tqdm

from common.evaluation import model_is_quantized
from common.utils import (
    ai_runner_interp,
    ai_interp_input_quant,
    ai_interp_outputs_dequant,
    display_figures,
    log_to_file,
)
from gaze_estimation.pt.src.utils.metrics import angular_error_deg
from .utils import gaze_angles, prediction_rows, save_predictions_csv, unpack_gaze_batch


SUPPORTED_TARGETS = {"host", "stedgeai_host", "stedgeai_n6", "stedgeai_h7p"}


class ONNXModelEvaluator:
    """Evaluate float or QDQ ONNX gaze models using normalized PyTorch batches.

    Labels and outputs are [pitch, yaw] in radians. The service returns mean
    angular error in degrees (lower is better), not classification accuracy.
    """

    def __init__(self, cfg, model, dataloaders=None):
        self.cfg = cfg
        self.input_model = model
        dataloaders = dataloaders or {}
        self.test_ds = dataloaders.get("test")
        self.valid_ds = dataloaders.get("valid")
        output_dir = getattr(cfg, "output_dir", None)
        self.output_dir = Path(output_dir or HydraConfig.get().runtime.output_dir)
        self.display_figures = bool(getattr(cfg.general, "display_figures", False))
        evaluation = getattr(cfg, "evaluation", None)
        self.target = (getattr(evaluation, "target", None) or "host").lower()
        if self.target not in SUPPORTED_TARGETS:
            raise ValueError(f"Unsupported evaluation target: {self.target}")
        self.input_chpos = (getattr(evaluation, "input_chpos", None) or "chlast").lower()
        if self.input_chpos not in {"chfirst", "chlast"}:
            raise ValueError("evaluation.input_chpos must be 'chfirst' or 'chlast'")
        self.max_samples = getattr(evaluation, "max_samples", None)
        if self.max_samples is not None and (
            isinstance(self.max_samples, bool)
            or not isinstance(self.max_samples, int)
            or self.max_samples <= 0
        ):
            raise ValueError("evaluation.max_samples must be a positive integer")
        self.eval_ds = None
        self.name_ds = None
        self.metrics = None

    def _prepare_evaluation(self):
        # An empty explicitly selected loader is an error, not a fallback.
        if self.test_ds is not None:
            self.eval_ds, self.name_ds = self.test_ds, "test_set"
            print(f"Using test dataset for evaluation: {self.test_ds}")
        elif self.valid_ds is not None:
            self.eval_ds, self.name_ds = self.valid_ds, "validation_set"
        else:
            raise ValueError("A labeled test or validation dataloader is required for gaze evaluation")

    def _get_target(self):
        return self.target

    def _get_model_type(self):
        model_path = getattr(self.input_model, "model_path", None)
        if not model_path:
            raise ValueError("ONNX evaluation requires a model.model_path attribute")
        return "quantized" if model_is_quantized(model_path) else "float"

    def _predict_batch(self, images, interpreter):
        predictions = []
        if self.target == "host":
            inputs = self.input_model.get_inputs()
            if len(inputs) != 1 or len(inputs[0].shape) != 4:
                raise ValueError("Gaze evaluation expects one NCHW image model input")
            if inputs[0].type != "tensor(float)":
                raise ValueError("Host evaluation expects float32 ONNX inputs, including QDQ models")
            batch_dimension = inputs[0].shape[0]
            batch_size = batch_dimension if isinstance(batch_dimension, int) and batch_dimension > 0 else len(images)
        else:
            # AI Runner target invocations operate on one image at a time.
            batch_size = 1

        for start in range(0, len(images), batch_size):
            data = images[start:start + batch_size]
            sample_count = len(data)
            if self.target == "host":
                # Static-batch models need padding for the final partial batch.
                if sample_count < batch_size:
                    data = np.concatenate((data, np.repeat(data[-1:], batch_size - sample_count, axis=0)))
                outputs = self.input_model.run(None, {inputs[0].name: data})
            else:
                if self.input_chpos == "chlast":
                    data = np.transpose(data, (0, 2, 3, 1))
                data = ai_interp_input_quant(interpreter, np.ascontiguousarray(data), ".onnx")
                outputs, _ = interpreter.invoke(data)
                outputs = ai_interp_outputs_dequant(interpreter, outputs)
            if len(outputs) != 1:
                raise ValueError("Gaze evaluation expects one pitch/yaw model output")
            predictions.append(gaze_angles(outputs[0], len(data))[:sample_count])
        return np.concatenate(predictions)

    def _run_evaluate(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        model_type = self._get_model_type()
        interpreter = None
        if self.target != "host":
            interpreter = ai_runner_interp(self.target, Path(self.input_model.model_path).name)

        # Accumulate metrics without materializing the full image dataset.
        count = 0
        absolute_sum = np.zeros(2, dtype=np.float64)
        squared_sum = np.zeros(2, dtype=np.float64)
        angular_sum = 0.0
        rows = []
        for batch in tqdm(self.eval_ds, desc=f"Evaluating {self.name_ds}"):
            images, labels, metadata = unpack_gaze_batch(batch)
            if self.max_samples is not None:
                remaining = self.max_samples - count
                images, labels = images[:remaining], labels[:remaining]
            if len(images) == 0:
                continue
            predictions = self._predict_batch(images, interpreter)
            difference = predictions.astype(np.float64) - labels
            absolute_sum += np.abs(difference).sum(axis=0)
            squared_sum += np.square(difference).sum(axis=0)
            angular_sum += angular_error_deg(
                torch.from_numpy(predictions).double(),
                torch.from_numpy(labels).double(),
                reduction="sum",
            ).item()
            rows.extend(prediction_rows(predictions, labels, metadata, count))
            count += len(images)
            if self.max_samples is not None and count >= self.max_samples:
                break
        if count == 0:
            raise ValueError("The evaluation dataloader did not produce any samples")

        mean_ang = angular_sum / count
        mean_mae = absolute_sum / count
        rmse = np.sqrt(squared_sum / count)
        self.metrics = {"mae": mean_mae, "rmse": rmse, "ang": mean_ang, "samples": count}
        print(f"[INFO] : Evaluation angular error on {self.name_ds}: {mean_ang:.6f} deg")
        print(f"[INFO] : Evaluation MAE (rad): pitch={mean_mae[0]:.6f}, yaw={mean_mae[1]:.6f}")
        print(f"[INFO] : Evaluation RMSE (rad): pitch={rmse[0]:.6f}, yaw={rmse[1]:.6f}")
        log_to_file(self.output_dir, f"{model_type} onnx model on {self.target}\n"
                    f"Evaluation angular error: {mean_ang:.6f} deg\n"
                    f"Evaluation MAE: pitch={mean_mae[0]:.6f}, yaw={mean_mae[1]:.6f}\n"
                    f"Evaluation RMSE: pitch={rmse[0]:.6f}, yaw={rmse[1]:.6f}")
        prefix = "int" if model_type == "quantized" else "float"
        mlflow.log_metric(f"{prefix}_ang_{self.name_ds}", mean_ang)
        for index, angle in enumerate(("pitch", "yaw")):
            mlflow.log_metric(f"{prefix}_mae_{angle}_{self.name_ds}", float(mean_mae[index]))
            mlflow.log_metric(f"{prefix}_rmse_{angle}_{self.name_ds}", float(rmse[index]))
        save_predictions_csv(rows, self.output_dir / f"{prefix}_gaze_predictions_{self.name_ds}.csv")
        if self.display_figures:
            display_figures(self.cfg)
        return mean_ang, self.metrics

    def evaluate(self):
        self._prepare_evaluation()
        ang, _ = self._run_evaluate()
        print("[INFO] : Evaluation complete.")
        return ang