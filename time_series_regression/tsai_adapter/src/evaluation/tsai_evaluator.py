# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import mlflow
from common.utils import log_to_file
from time_series_regression.tsai_adapter.src.evaluation.eval_utils import compute_metrics, iter_target_metrics, prediction_scatter
from pathlib import Path

class TsaiRegressionEvaluator:
    """Evaluate native tsai models on the regression validation/test split.

    Inputs:
        cfg: Parsed runtime configuration.
        model: Either a `Learner` loaded from `.pkl` or a model specification used
            to instantiate a `TSRegressor`.
        dataloaders: Dictionary returned by the dataset wrapper.

    Outputs:
        `evaluate()` returns a dictionary with `loss`, `mae`, `rmse`, and `r_squared` values.
        Metrics are also logged to MLflow.
    """

    def __init__(self, cfg=None, model=None, dataloaders=None):
        """Initialize the native tsai regression evaluator.

        Args:
            cfg: Parsed runtime configuration.
            model: Loaded tsai ``Learner`` or model specification.
            dataloaders: Dataset dictionary with ``"test"`` and/or ``"valid"`` keys.
        """
        self.cfg = cfg
        self.model = model
        self.dataloaders = dataloaders or {}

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



    def evaluate(self):
        """Run native tsai evaluation.

        Returns:
            dict: `{"mae": float, "rmse": float, "r_squared": float}`.
        """

        eval_dl, split_name = self._resolve_eval_dl()

        preds, targs = self.model.get_preds(dl=eval_dl)
        preds_np = preds.numpy()
        targs_np = targs.numpy()
        metrics = compute_metrics(preds_np, targs_np)

        mlflow.log_metric(f"tsai_{split_name}_mae", metrics["mae"])
        mlflow.log_metric(f"tsai_{split_name}_rmse", metrics["rmse"])
        mlflow.log_metric(f"tsai_{split_name}_r_squared", metrics["r_squared"])
        for target_index, mae_value, rmse_value, r_squared_value in iter_target_metrics(metrics):
            mlflow.log_metric(f"tsai_{split_name}_target_{target_index}_mae", mae_value)
            mlflow.log_metric(f"tsai_{split_name}_target_{target_index}_rmse", rmse_value)
            mlflow.log_metric(f"tsai_{split_name}_target_{target_index}_r_squared", r_squared_value)

        print(f"Tsai {split_name} MAE: {metrics['mae']:.4f}")
        print(f"Tsai {split_name} RMSE: {metrics['rmse']:.4f}")
        print(f"Tsai {split_name} R^2: {metrics['r_squared']:.4f}")
        for target_index, mae_value, rmse_value, r_squared_value in iter_target_metrics(metrics):
            print(
                f"Tsai {split_name} target_{target_index} MAE: {mae_value:.4f}, "
                f"RMSE: {rmse_value:.4f}, R^2: {r_squared_value:.4f}"
            )
        prediction_scatter(scatter_path= Path(self.cfg.output_dir), preds_np=preds_np, targs_np=targs_np, split_name=split_name)
        log_to_file(self.cfg.output_dir, f"MAE of tsai model : {metrics['mae']:.6f}")
        log_to_file(self.cfg.output_dir, f"RMSE of tsai model : {metrics['rmse']:.6f}")
        log_to_file(self.cfg.output_dir, f"R_squared of tsai model : {metrics['r_squared']:.6f}")
        for target_index, mae_value, rmse_value, r_squared_value in iter_target_metrics(metrics):
            log_to_file(
                self.cfg.output_dir,
                f"Target {target_index} metrics of tsai model : MAE={mae_value:.6f}, RMSE={rmse_value:.6f}, R_squared={r_squared_value:.6f}",
            )

        return {**metrics, "split": split_name}
