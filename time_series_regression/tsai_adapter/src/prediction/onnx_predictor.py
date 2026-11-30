# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from pathlib import Path

import matplotlib.pyplot as plt
import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import mlflow
import numpy as np
import onnxruntime as ort
from tabulate import tabulate

from common.utils import ai_runner_interp, ai_interp_input_quant, ai_interp_outputs_dequant, log_to_file
from time_series_regression.tsai_adapter.src.utils import ai_runner_invoke


DISPLAY_ROWS_LIMIT = 100


class TsaiOnnxRegressionPredictor:
    """Run prediction for TSR ONNX models and display outputs.

    Attributes:
        cfg: Parsed runtime configuration.
        model: ONNX Runtime ``InferenceSession`` used for inference.
        dataloaders: Dictionary of resolved dataloaders with ``"predict"`` key.
        output_dir: Directory where plots and logs are written.
    """

    def __init__(self, cfg=None, model=None, dataloaders=None):
        """Initialize the TSR ONNX predictor.

        Role:
            Store runtime configuration, the loaded ONNX Runtime session or
            model handle, and the dataloaders used during prediction.

        Inputs:
            cfg: Parsed runtime configuration.
            model: Optional ONNX Runtime session. If not provided, the predictor
                loads one from `cfg.model.model_path`.
            dataloaders: Dictionary of resolved dataloaders. Expected keys may
                include `predict`, `test`, `valid`, and `train`.

        Outputs:
            None.
        """
        self.cfg = cfg
        self.model = model
        self.dataloaders = dataloaders or {}
        self.output_dir = Path(self.cfg.output_dir)

    def _predict_dl_has_targets(self, predict_dl) -> bool:
        batch = predict_dl.one_batch()
        if not isinstance(batch, (tuple, list)):
            return False
        return len(batch) > 1

    def _get_target(self) -> str:
        """
        Retrieves the prediction target from the configuration.
        """
        if self.cfg.prediction and self.cfg.prediction.target:
            return self.cfg.prediction.target
        return "host"

    def _get_ai_runner_interpreter(self, target: str):
        """
        Retrieves the AI runner interpreter for the specified target ('host' returns None).
        """
        name_model = os.path.basename(self.cfg.model.model_path)
        return ai_runner_interp(target, name_model)

    def _format_prediction_table(self, predictions: np.ndarray, targets: np.ndarray | None) -> str:
        """Build the terminal table for the ONNX prediction preview.

        Role:
            Format the first 100 prediction rows into a readable terminal table.
            Include targets when they are available in the resolved split.

        Inputs:
            predictions: NumPy array containing ONNX predictions.
            targets: Optional NumPy array containing aligned targets.

        Outputs:
            str: A formatted table string ready to print.
        """
        preds_flat = predictions.reshape(predictions.shape[0], -1) if predictions.ndim > 1 else predictions[:, None]
        targs_flat = None
        if targets is not None:
            targs_flat = targets.reshape(targets.shape[0], -1) if targets.ndim > 1 else targets[:, None]
        display_count = min(DISPLAY_ROWS_LIMIT, preds_flat.shape[0])

        headers = ["sample_index"]
        headers.extend([f"prediction_{i}" for i in range(preds_flat.shape[1])])
        if targs_flat is not None:
            headers.extend([f"target_{i}" for i in range(targs_flat.shape[1])])

        rows = []
        for index in range(display_count):
            row = [index]
            row.extend(np.round(preds_flat[index], 6).tolist())
            if targs_flat is not None:
                row.extend(np.round(targs_flat[index], 6).tolist())
            rows.append(row)

        return tabulate(rows, headers=headers, tablefmt="grid", showindex=False)

    def _save_prediction_plot(self, predictions: np.ndarray, targets: np.ndarray | None, split_name: str) -> list[Path]:
        """Create and save the ONNX prediction graph.

        Role:
            Generate a line plot of ONNX predictions across the selected split,
            optionally overlaying target values when they exist.

        Inputs:
            predictions: NumPy array containing the full set of ONNX
                predictions.
            targets: Optional NumPy array containing the aligned targets.
            split_name: Name of the split used during prediction.

        Outputs:
            list[Path]: Filesystem paths of the saved PNG plot(s).
        """
        preds_flat = predictions.reshape(predictions.shape[0], -1) if predictions.ndim > 1 else predictions[:, None]
        targs_flat = None
        if targets is not None:
            targs_flat = targets.reshape(targets.shape[0], -1) if targets.ndim > 1 else targets[:, None]
        sample_index = np.arange(preds_flat.shape[0])
        plot_paths = []

        for dim in range(preds_flat.shape[1]):
            if preds_flat.shape[1] == 1:
                plot_path = self.output_dir / f"prediction_plot_{split_name}.png"
            else:
                plot_path = self.output_dir / f"prediction_plot_{split_name}_output_{dim}.png"

            plt.figure(figsize=(12, 6))
            plt.plot(sample_index, preds_flat[:, dim], label=f"prediction_{dim}", linewidth=1.5)
            if targs_flat is not None:
                plt.plot(sample_index, targs_flat[:, dim], label=f"target_{dim}", linestyle="--", linewidth=1.2)

            plt.xlabel("Sample index")
            plt.ylabel("Value")
            if targs_flat is not None:
                plt.title(f"Predictions vs Targets ({split_name}, output {dim})" if preds_flat.shape[1] > 1 else f"Predictions vs Targets ({split_name})")
            else:
                plt.title(f"Predictions ({split_name}, output {dim})" if preds_flat.shape[1] > 1 else f"Predictions ({split_name})")
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(plot_path)
            plt.close()
            plot_paths.append(plot_path)

        return plot_paths

    def predict(self):
        """Run ONNX prediction, print a preview, and save the comparison plot.

        Role:
            Execute inference on the resolved prediction split using ONNX
            Runtime, automatically handling fixed-batch ONNX exports, print the
            first 100 rows in the terminal, save the prediction graph, and log
            metadata to MLflow.

        Inputs:
            None. Uses `self.model`, `self.cfg`, and `self.dataloaders`.

        Outputs:
            dict: Summary containing the resolved split name and the saved plot
            paths under the keys `split` and `prediction_plot_paths`.
        """
        predict_dl = self.dataloaders.get("predict")
        target = self._get_target()
        if target == "host":
            session = self.model or ort.InferenceSession(str(self.cfg.model.model_path))
            input_name = session.get_inputs()[0].name
            output_name = session.get_outputs()[0].name
            ai_runner_interpreter = None
        elif target in ("stedgeai_host", "stedgeai_n6", "stedgeai_h7p"):
            ai_runner_interpreter = self._get_ai_runner_interpreter(target)
        else:
            raise ValueError(f"\nUnsupported prediction target: {target}")

        predictions = []
        targets = []
        include_targets = self._predict_dl_has_targets(predict_dl)
        for batch in predict_dl:
            if isinstance(batch, (tuple, list)):
                xb = batch[0]
                yb = batch[1] if include_targets and len(batch) > 1 else None
            else:
                xb = batch
                yb = None

            if isinstance(xb, (tuple, list)):
                xb = xb[0]
            if yb is not None and isinstance(yb, (tuple, list)):
                yb = yb[0]

            xb_np = xb.cpu().numpy().astype(np.float32, copy=False)
            batch_predictions = []
            for sample_index in range(xb_np.shape[0]):
                sample = xb_np[sample_index : sample_index + 1]
                if target == "host":
                    sample_output = session.run([output_name], {input_name: sample})[0]
                else:
                    sample_proc = ai_interp_input_quant(ai_runner_interpreter, sample, '.onnx')
                    raw_out = ai_runner_invoke(sample_proc, ai_runner_interpreter)
                    sample_output = ai_interp_outputs_dequant(ai_runner_interpreter, [raw_out])[0]
                batch_predictions.append(sample_output.astype(np.float32, copy=False))
            outputs_np = np.concatenate(batch_predictions, axis=0)

            predictions.append(outputs_np)
            if include_targets and yb is not None:
                targets.append(yb.cpu().numpy().astype(np.float32, copy=False))

        predictions = np.concatenate(predictions, axis=0)
        targets = np.concatenate(targets, axis=0) if targets else None
        prediction_table = self._format_prediction_table(predictions=predictions, targets=targets)
        plot_paths = self._save_prediction_plot(predictions=predictions, targets=targets, split_name="predict")

        print(f"[INFO] : Displaying the first {min(DISPLAY_ROWS_LIMIT, predictions.shape[0])} prediction rows.")
        print(prediction_table)

        mlflow.log_param("prediction_split", "predict")
        mlflow.log_param("prediction_model_path", str(self.cfg.model.model_path))
        for plot_path in plot_paths:
            mlflow.log_artifact(str(plot_path))
        log_to_file(self.cfg.output_dir, f"Prediction split : predict")
        for plot_path in plot_paths:
            log_to_file(self.cfg.output_dir, f"Prediction plot : {plot_path}")
        print(f"[INFO] : Saved prediction plot(s) to {[str(path) for path in plot_paths]}")
        return {"split": "predict", "prediction_plot_paths": [str(path) for path in plot_paths]}