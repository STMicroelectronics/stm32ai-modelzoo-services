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
import numpy as np
import torch

from time_series_classification.tsai_adapter.src.evaluation.eval_utils import softmax
from time_series_classification.tsai_adapter.src.prediction.pred_utils import report_predictions


class TsaiClassificationPredictor:
    """Run class prediction with a tsai learner and report the results.

    Attributes:
        cfg: Parsed runtime configuration.
        model: Loaded tsai ``Learner`` used for inference.
        dataloaders: Dictionary of resolved dataloaders with ``"predict"`` key and the ``"classes"`` list.
    """

    def __init__(self, cfg=None, model=None, dataloaders=None):
        """Initialize the TSC tsai predictor.

        Args:
            cfg: Parsed runtime configuration.
            model: Loaded tsai learner used for inference.
            dataloaders: Dictionary of resolved dataloaders (``predict``, ``test``, ``valid``, ``train``).
        """
        self.cfg = cfg
        self.model = model
        self.dataloaders = dataloaders or {}

    def _predict(self, predict_dl):
        """Return ``(probabilities, targets | None)`` for every sample of the dataloader."""
        torch_model = self.model.model.eval()
        device = next(torch_model.parameters()).device
        probs, targets = [], []
        with torch.no_grad():
            for batch in predict_dl:
                xb = batch[0] if isinstance(batch, (tuple, list)) else batch
                logits = torch_model(xb.to(device).float()).detach().cpu().numpy()
                probs.append(softmax(logits))
                if isinstance(batch, (tuple, list)) and len(batch) > 1:
                    targets.append(batch[1].cpu().numpy())
        return np.concatenate(probs, axis=0), (np.concatenate(targets, axis=0) if targets else None)

    def predict(self):
        """Run tsai prediction, print a preview, save the CSV/plots and log metadata to MLflow.

        Returns:
            dict: ``split``, ``prediction_plot_paths``, ``prediction_csv_path`` and ``metrics``
            (classification metrics when the prediction split carries labels, else ``None``).
        """
        predict_dl = self.dataloaders.get("predict")
        probs, targets = self._predict(predict_dl)
        model_path = getattr(self.model, "model_path", self.cfg.model.model_path)
        mlflow.log_param("prediction_split", "predict")
        mlflow.log_param("prediction_model_path", str(model_path))
        result = report_predictions(self.cfg, probs, targets, self.dataloaders.get("classes"))
        for plot_path in result["prediction_plot_paths"]:
            mlflow.log_artifact(str(plot_path))
        mlflow.log_artifact(str(result["prediction_csv_path"]))
        return result
