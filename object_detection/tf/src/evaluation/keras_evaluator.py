# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
import json
import tqdm
import tensorflow as tf
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import mlflow
import matplotlib.pyplot as plt
from faster_coco_eval import COCO, COCOeval_faster
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from timeit import default_timer as timer
from datetime import timedelta
from tabulate import tabulate
from pathlib import Path

from object_detection.tf.src.postprocessing import get_detections, nms_box_filtering
from object_detection.tf.src.utils import calculate_average_metrics
from common.utils import log_to_file, count_h5_parameters


class KerasModelEvaluator:
    """
    A class to evaluate Keras object detection models.

    Args:
        cfg (DictConfig): Configuration object for evaluation.
        model (tf.keras.Model): The Keras model to evaluate.
        dataloaders (dict): Dictionary containing datasets for testing and validation.
    """
    def __init__(self, cfg: DictConfig, model: tf.keras.Model,
                 dataloaders: dict = None):
        self.cfg = cfg
        self.model = model
        self.test_ds = dataloaders['test']
        self.valid_ds = dataloaders['valid']
        self.test_gt = dataloaders.get('test_gt')
        self.output_dir = HydraConfig.get().runtime.output_dir
        self.class_names = cfg.dataset.class_names
        self.display_figures = cfg.general.display_figures
        self.eval_ds = None
        self.name_ds = None

    def _prepare_evaluation(self):
        """
        Prepares the evaluation process by selecting the appropriate dataset.
        """
        if self.test_ds:
            self.eval_ds = self.test_ds
            self.name_ds = "test_set"
        elif self.valid_ds:
            self.eval_ds = self.valid_ds
            self.name_ds = "validation_set"
        else:
            print("No eval ds")
            
            

    def _display_objdet_metrics(self, metrics, class_names):
        table = []
        classes = list(metrics.keys())
        for c in sorted(classes):
            table.append([
                class_names[c],
                round(100 * metrics[c].pre, 1),
                round(100 * metrics[c].rec, 1),
                round(100 * metrics[c].ap, 1)])

        print()
        headers = ["Class name", "Precision %", "  Recall %", "   AP %  "]
        print()
        print(tabulate(table, headers=headers, tablefmt="pipe", numalign="center"))

        mpre, mrec, mAP = calculate_average_metrics(metrics)

        print("\nAverages over classes %:")
        print("-----------------------")
        print(" Mean precision: {:.1f}".format(100 * mpre))
        print(" Mean recall:    {:.1f}".format(100 * mrec))
        print(" Mean AP (mAP):  {:.1f}".format(100 * mAP))

    def _plot_precision_versus_recall(self, metrics, class_names, plots_dir):
        """
        Plot the precision versus recall curves. AP values are the areas under these curves.
        """
        if os.path.exists(plots_dir):
            import shutil
            shutil.rmtree(plots_dir)
        os.makedirs(plots_dir)

        for c in list(metrics.keys()):
            figure = plt.figure(figsize=(10, 10))
            plt.xlabel("recall")
            plt.ylabel("interpolated precision")
            plt.title("Class '{}' (AP = {:.2f})".
                      format(class_names[c], metrics[c].ap * 100))
            plt.plot(metrics[c].interpolated_precision, metrics[c].interpolated_recall)
            plt.grid()
            plt.savefig(f"{plots_dir}/{class_names[c]}.png")
            plt.close(figure)

    def _run_evaluate(self):
        """
        Runs the evaluation process and computes metrics.

        Returns:
            dict: Dictionary of evaluation metrics for each class.
        """
        # Count the number of parameters in the model and log them
        count_h5_parameters(output_dir=self.output_dir,
                            model=self.model)
        tf.print(f'[INFO] : Evaluating the Keras object detection model using {self.name_ds}...')
        input_shape = self.model.input_shape[1:] #self.model.input.shape[1:3]
        dataset_size = sum([x.shape[0] for x, _ in self.eval_ds])

        exmpl, _ = iter(self.eval_ds).next()
        batch_size = exmpl.shape[0]

        _, labels = iter(self.eval_ds).next()
        num_labels = int(tf.shape(labels)[1])

        cpp = self.cfg.postprocessing
        metrics_data = None
        num_detections = 0

        start_time = timer()
        coco_predictions = []
        for i, data in enumerate(tqdm.tqdm(self.eval_ds)):
            images, gt_labels = data
            image_size = tf.shape(images)[1:3]

            predictions = self.model(images)

            boxes, scores = get_detections(self.cfg, predictions, image_size)
            #=========================================================================================================
            nmsed_boxes, nmsed_scores, nmsed_classes = nms_box_filtering(
                boxes, scores,
                max_boxes=cpp.max_detection_boxes,
                score_threshold=cpp.confidence_thresh,
                iou_threshold=cpp.NMS_thresh,
            )
            nmsed_boxes = nmsed_boxes.numpy()    # [batch, max_boxes, 4]  x1y1x2y2 norm
            nmsed_scores = nmsed_scores.numpy()  # [batch, max_boxes]
            nmsed_classes = nmsed_classes.numpy()  # [batch, max_boxes]

            img_h_model, img_w_model = image_size[0], image_size[1]
            current_batch_size = nmsed_boxes.shape[0]

            # Extract img_id from GT labels: shape [batch, num_labels, 8] for TF,
            # layout: [img_id, img_width, img_height, class_id, x, y, w, h]
            batch_img_ids     = [int(gt_labels[b, 0, 0]) for b in range(current_batch_size)]
            batch_img_widths  = [int(gt_labels[b, 0, 1]) for b in range(current_batch_size)]
            batch_img_heights = [int(gt_labels[b, 0, 2]) for b in range(current_batch_size)]

            for b in range(current_batch_size):
                img_id   = batch_img_ids[b]
                img_w_og = batch_img_widths[b]  if batch_img_widths[b]  > 1 else img_w_model
                img_h_og = batch_img_heights[b] if batch_img_heights[b] > 1 else img_h_model
                for d in range(nmsed_boxes.shape[1]):
                    score = float(nmsed_scores[b, d])
                    if score == 0.0:
                        continue
                    x1_n, y1_n, x2_n, y2_n = nmsed_boxes[b, d]
                    coco_predictions.append({
                        "image_id": img_id,
                        "category_id": int(nmsed_classes[b, d]) + 1,  # 1-based to match GT
                        "bbox": [
                            round(float(x1_n) * img_w_og, 2),
                            round(float(y1_n) * img_h_og, 2),
                            round(float(x2_n - x1_n) * img_w_og, 2),
                            round(float(y2_n - y1_n) * img_h_og, 2),
                        ],
                        "score": round(score, 4),
                    })

            #=========================================================================================================

        end_time = timer()
        eval_run_time = int(end_time - start_time)
        print("Evaluation run time: " + str(timedelta(seconds=eval_run_time)))

        #==============================================================================================================

        # Save COCO predictions JSON
        """coco_pred_path = os.path.join(self.output_dir, "coco_pred_tmp.json")
        with open(coco_pred_path, "w") as f:
            json.dump(coco_predictions, f, indent=2)
        print(f"COCO predictions saved to {coco_pred_path} ({len(coco_predictions)} detections)")"""

        # --- COCO mAP evaluation via faster_coco_eval ---
        ap_50_95=0
        ap_50=0
        if not coco_predictions:
            print("[WARN] No predictions — skipping COCO evaluation.")
        elif self.test_gt is None:
            print("[WARN] No ground truth available — skipping COCO evaluation.")
        else:
            coco_gt = COCO()
            coco_gt.dataset = self.test_gt
            coco_gt.createIndex()

            coco_dt = coco_gt.loadRes(coco_predictions)
            evaluator = COCOeval_faster(coco_gt, coco_dt, "bbox")
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()

            ap_50_95 = float(evaluator.stats[0])
            ap_50    = float(evaluator.stats[1])

            print("\n--- COCO mAP ---")
            print(f"  AP@[0.50:0.95] : {ap_50_95:.4f}")
            print(f"  AP@0.50        : {ap_50:.4f}")
            log_to_file(self.output_dir, f"Keras object detection model dataset used: {self.cfg.dataset.dataset_name}")
            model_type = "float"
            log_to_file(self.output_dir, f"{model_type}_model_AP_50_95: {ap_50_95:.4f}")
            log_to_file(self.output_dir, f"{model_type}_model_AP_50: {ap_50:.4f}")
            mlflow.log_metric(f"{model_type}_model_AP_50_95", round(100 * ap_50_95, 4))
            mlflow.log_metric(f"{model_type}_model_AP_50",    round(100 * ap_50,    4))
        #==============================================================================================================
        return {"ap_50_95": ap_50_95, "ap_50": ap_50}

    def evaluate(self):
        """
        Executes the full evaluation process.

        Returns:
            dict: Dictionary of evaluation metrics for each class.
        """
        self._prepare_evaluation()
        return self._run_evaluate()
