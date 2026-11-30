# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
import time
import warnings
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import mlflow
import numpy as np
import onnxruntime as ort
import tqdm

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from common.utils import log_to_file

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

NUM_CLASSES_EVAL = None    # Set to None to evaluate all classes # DEBUG only


class ONNXModelEvaluator:
    """
    ONNX semantic segmentation evaluator.
    Computes mean IoU on the validation/test set.
    """

    def __init__(
        self,
        cfg: DictConfig,
        model: object,
        dataloaders: dict = None,
    ):

        self.cfg = cfg
        self.input_model = model
        self.test_loader = dataloaders.get("test", None)
        self.valid_loader = dataloaders["valid"]
        self.output_dir = HydraConfig.get().runtime.output_dir

        #self.num_classes = cfg.dataset.num_classes
        self.num_classes = NUM_CLASSES_EVAL if NUM_CLASSES_EVAL is not None else cfg.dataset.num_classes
        self.ignore_label = 255

        # Create ONNX Runtime session once
        self.session = ort.InferenceSession(self.input_model.model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def _prepare_evaluation(self):
        """
        Select evaluation dataloader.
        """
        if self.test_loader is not None:
            self.eval_loader = self.test_loader
            self.name_ds = "test_set"
        else:
            self.eval_loader = self.valid_loader
            self.name_ds = "validation_set"

    def _ensure_output_dir(self):
        """
        Create output directory if needed.
        """
        os.makedirs(self.output_dir, exist_ok=True)

    def _update_confusion(self, pred, label):
        """
        Update confusion matrix for one image.
        """
        mask = (label != self.ignore_label) & (label < self.num_classes)

        pred = pred[mask].astype(np.int64)
        label = label[mask].astype(np.int64)
        hist = np.bincount(self.num_classes * label + pred, minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes)
        return hist

    def _compute_miou(self, confusion):
        """
        Compute mean IoU.
        """
        tp = np.diag(confusion)
        fp = confusion.sum(axis=0) - tp
        fn = confusion.sum(axis=1) - tp
        ious = tp / (tp + fp + fn + 1e-6)
        return float(np.nanmean(ious))

    def _run_evaluate(self):
        self._ensure_output_dir()
        confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        total_images = 0
        print(f"[INFO] : Evaluating ONNX model on {self.name_ds}...")

        for images, labels in tqdm.tqdm(self.eval_loader):
            images = images.cpu().numpy()
            labels = labels.squeeze(1).cpu().numpy()
            # -----------------------------
            # ONNX inference
            # -----------------------------
            logits = self.session.run(None, {self.input_name: images})[0]

            # -----------------------------
            # Argmax
            # -----------------------------
            # Only use first N logits: for fast debugging
            pred = np.argmax(logits[:, :self.num_classes], axis=1).astype(np.uint8)

            # -----------------------------
            # Update confusion matrix
            # -----------------------------
            batch_size = pred.shape[0]

            for i in range(batch_size):
                confusion += self._update_confusion(pred[i], labels[i])

            total_images += batch_size

        miou = self._compute_miou(confusion)

        print()
        print("========== RESULTS ==========")
        print(f"Dataset            : {self.name_ds}")
        print(f"Images             : {total_images}")
        print(f"Mean IoU           : {miou * 100:.2f}%")
        print("=============================")

        mlflow.log_metric(f"onnx_miou_{self.name_ds}", miou * 100)
        log_to_file(self.output_dir, f"ONNX model evaluation on {self.name_ds}")
        log_to_file(self.output_dir, f"Mean IoU : {miou * 100:.2f}%")

        return miou

    def evaluate(self):
        """
        Run evaluation.
        """
        self._prepare_evaluation()
        miou = self._run_evaluate()
        print("[INFO] : Evaluation complete.")

        return miou
