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
import onnxruntime as ort

from common.utils import ai_runner_interp, ai_interp_input_quant, ai_interp_outputs_dequant
from time_series_classification.tsai_adapter.src.evaluation.eval_utils import softmax
from time_series_classification.tsai_adapter.src.prediction.pred_utils import report_predictions
from time_series_classification.tsai_adapter.src.utils import ai_runner_invoke


class TsaiOnnxClassificationPredictor:
    """Run class prediction with an ONNX model (host or on-target/emulated) and report the results.

    Attributes:
        cfg: Parsed runtime configuration.
        model: ONNX Runtime ``InferenceSession`` used for inference.
        dataloaders: Dictionary of resolved dataloaders with ``"predict"`` key and the ``"classes"`` list.
    """

    def __init__(self, cfg=None, model=None, dataloaders=None):
        """Initialize the TSC ONNX predictor.

        Args:
            cfg: Parsed runtime configuration.
            model: Optional ONNX Runtime session. If not provided, the predictor
                loads one from `cfg.model.model_path`.
            dataloaders: Dictionary of resolved dataloaders (``predict``, ``test``, ``valid``, ``train``).
        """
        self.cfg = cfg
        self.model = model
        self.dataloaders = dataloaders or {}

    def _get_target(self) -> str:
        """Retrieves the prediction target from the configuration."""
        if self.cfg.prediction and self.cfg.prediction.target:
            return self.cfg.prediction.target
        return "host"

    def _get_ai_runner_interpreter(self, target: str):
        """Retrieves the AI runner interpreter for the specified target ('host' returns None)."""
        name_model = os.path.basename(self.cfg.model.model_path)
        return ai_runner_interp(target, name_model)

    def predict(self):
        """Run ONNX prediction, print a preview, save the CSV/plots and log metadata to MLflow.

        Returns:
            dict: ``split``, ``prediction_plot_paths``, ``prediction_csv_path`` and ``metrics``
            (classification metrics when the prediction split carries labels, else ``None``).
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

        logits, targets = [], []
        for batch in predict_dl:
            xb = batch[0] if isinstance(batch, (tuple, list)) else batch
            xb_np = xb.cpu().numpy().astype(np.float32, copy=False)
            for sample_index in range(xb_np.shape[0]):
                sample = xb_np[sample_index : sample_index + 1]
                if target == "host":
                    sample_output = session.run([output_name], {input_name: sample})[0]
                else:
                    sample_proc = ai_interp_input_quant(ai_runner_interpreter, sample, '.onnx')
                    raw_out = ai_runner_invoke(sample_proc, ai_runner_interpreter)
                    sample_output = ai_interp_outputs_dequant(ai_runner_interpreter, [raw_out])[0]
                logits.append(np.asarray(sample_output, dtype=np.float32).reshape(1, -1))
            if isinstance(batch, (tuple, list)) and len(batch) > 1:
                targets.append(batch[1].cpu().numpy())

        probs = softmax(np.concatenate(logits, axis=0))
        targets = np.concatenate(targets, axis=0) if targets else None
        mlflow.log_param("prediction_split", "predict")
        mlflow.log_param("prediction_model_path", str(self.cfg.model.model_path))
        result = report_predictions(self.cfg, probs, targets, self.dataloaders.get("classes"))
        for plot_path in result["prediction_plot_paths"]:
            mlflow.log_artifact(str(plot_path))
        mlflow.log_artifact(str(result["prediction_csv_path"]))
        return result
