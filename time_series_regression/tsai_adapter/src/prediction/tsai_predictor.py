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
from tabulate import tabulate

from common.utils import log_to_file


DISPLAY_ROWS_LIMIT = 100


class TsaiRegressionPredictor:
    """Run prediction for TSR tsai learner models and display outputs.

    Attributes:
        cfg: Parsed runtime configuration.
        model: Loaded tsai ``Learner`` used for inference.
        dataloaders: Dictionary of resolved dataloaders with ``"predict"`` key.
        output_dir: Directory where plots and logs are written.
    """

    def __init__(self, cfg=None, model=None, dataloaders=None):
        """Initialize the TSR tsai predictor.

        Role:
            Store runtime configuration, the loaded tsai learner, and the
            available dataloaders used to resolve the prediction split and write
            prediction artifacts.

        Inputs:
            cfg: Parsed runtime configuration.
            model: Loaded tsai learner used for inference.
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
        """Check whether the prediction dataloader yields targets.

        Args:
            predict_dl: Dataloader to probe with a single batch.
    
        Returns:
            bool: ``True`` when each batch contains at least two elements (x, y).
        """
        batch = predict_dl.one_batch()
        if not isinstance(batch, (tuple, list)):
            return False
        return len(batch) > 1

    def _format_prediction_table(self, predictions: np.ndarray, targets: np.ndarray | None) -> str:
        """Build the terminal table for the prediction preview.

        Role:
            Format the first 100 prediction rows into a readable grid for the
            terminal. When targets are available, include them beside the
            predicted values.

        Inputs:
            predictions: NumPy array of model predictions.
            targets: Optional NumPy array of target values aligned with the
                predictions.

        Outputs:
            str: A formatted table string ready to print to the terminal.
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
        """Create and save the prediction graph.

        Role:
            Generate a line plot of predicted values across the resolved split.
            When targets are available, overlay the corresponding target values
            on the same graph for comparison.

        Inputs:
            predictions: NumPy array containing the full set of predictions.
            targets: Optional NumPy array containing the full set of targets.
            split_name: Name of the split used for prediction, used in the plot
                title and output filename.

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
        """Run tsai prediction, print a preview, and save the comparison plot.

        Role:
            Execute inference on the resolved prediction split using the loaded
            tsai learner, print the first 100 rows of predictions to the
            terminal, save the prediction-versus-target graph, and log metadata
            to MLflow.

        Inputs:
            None. Uses `self.model`, `self.cfg`, and `self.dataloaders`.

        Outputs:
            dict: Summary containing the resolved split name and the saved plot
            paths under the keys `split` and `prediction_plot_paths`.
        """
        predict_dl = self.dataloaders.get("predict")
        has_targets = self._predict_dl_has_targets(predict_dl)
        preds, targs = self.model.get_preds(dl=predict_dl)
        preds_np = preds.numpy()
        if has_targets and targs is not None:
            targs_np = targs.numpy()
        else:
            targs_np = None
        prediction_table = self._format_prediction_table(predictions=preds_np, targets=targs_np)
        plot_paths = self._save_prediction_plot(predictions=preds_np, targets=targs_np, split_name="predict")

        print(f"[INFO] : Displaying the first {min(DISPLAY_ROWS_LIMIT, preds_np.shape[0])} prediction rows.")
        print(prediction_table)

        model_path = getattr(self.model, "model_path", self.cfg.model.model_path)
        mlflow.log_param("prediction_split", "predict")
        mlflow.log_param("prediction_model_path", str(model_path))
        for plot_path in plot_paths:
            mlflow.log_artifact(str(plot_path))
        log_to_file(self.cfg.output_dir, f"Prediction split : predict")
        for plot_path in plot_paths:
            log_to_file(self.cfg.output_dir, f"Prediction plot : {plot_path}")
        print(f"[INFO] : Saved prediction plot(s) to {[str(path) for path in plot_paths]}")
        return {"split": "predict", "prediction_plot_paths": [str(path) for path in plot_paths]}