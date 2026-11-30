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
from time_series_classification.tsai_adapter.src.evaluation.eval_utils import (
    compute_metrics,
    log_metrics_to_file,
    log_metrics_to_mlflow,
    plot_confusion_matrix,
    print_metrics,
)


class TsaiClassificationEvaluator:
    """Evaluate native tsai models on the classification validation/test split.

    Inputs:
        cfg: Parsed runtime configuration.
        model: Learner loaded from a `.pkl` file (or returned by the trainer).
        dataloaders: Dictionary returned by the dataset wrapper.

    Outputs:
        `evaluate()` returns a dictionary with the classification metrics (accuracy, balanced
        accuracy, macro/weighted precision/recall/F1, loss, confusion matrix, per-class values).
        Metrics are also logged to MLflow and the run log, and the confusion matrix is saved.
    """

    def __init__(self, cfg=None, model=None, dataloaders=None):
        """Initialize the native tsai classification evaluator.

        Args:
            cfg: Parsed runtime configuration.
            model: Loaded tsai ``Learner``.
            dataloaders: Dataset dictionary with ``"test"`` and/or ``"valid"`` keys.
        """
        self.cfg = cfg
        self.model = model
        self.dataloaders = dataloaders or {}

    def _resolve_eval_dl(self):
        """Resolve evaluation dataloader and split name ("test" preferred over "validation")."""

        if self.dataloaders.get("test") is not None:
            return self.dataloaders.get("test"), "test"
        if self.dataloaders.get("valid") is not None:
            return self.dataloaders.get("valid"), "validation"
        raise ValueError("No evaluation dataloader available: both 'test' and 'valid' are None.")

    def evaluate(self):
        """Run native tsai evaluation.

        Returns:
            dict: Classification metrics plus the evaluated ``"split"``.
        """

        eval_dl, split_name = self._resolve_eval_dl()
        class_names = self.dataloaders.get("classes")

        probs, targs = self.model.get_preds(dl=eval_dl)
        metrics = compute_metrics(probs.numpy(), targs.numpy())

        log_metrics_to_mlflow(f"tsai_{split_name}", metrics)
        print_metrics(f"Tsai {split_name}", metrics, class_names)
        plot_confusion_matrix(self.cfg.output_dir, metrics, split_name, class_names)
        log_to_file(self.cfg.output_dir, f"Tsai model {split_name}:")
        log_metrics_to_file(self.cfg.output_dir, "tsai model", metrics, class_names)

        return {**metrics, "split": split_name}
