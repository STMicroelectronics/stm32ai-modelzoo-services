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
import numpy as np
import tqdm
import shutil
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
from object_detection.tf.src.models import model_family
from object_detection.tf.src.utils import ai_runner_invoke
from object_detection.tf.src.utils import calculate_average_metrics
from common.utils import (
    ai_runner_interp, ai_interp_input_quant, ai_interp_outputs_dequant, log_to_file, display_figures
)  # Common utilities for evaluation and visualization


class TFLiteQuantizedModelEvaluator:
    """
    A class to evaluate TensorFlow Lite (TFLite) quantized object detection models.

    Args:
        cfg (DictConfig): Configuration object for evaluation.
        model (object): The quantized TFLite Interpreter object.
        dataloaders (dict): Dictionary containing datasets for testing and validation.
    """
    def __init__(self, cfg: DictConfig, model: object,
                 dataloaders: dict = None):
        self.cfg = cfg
        self.quantized_model = model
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
        # Use the test dataset if available; otherwise, use the validation dataset
        if self.test_ds:
            self.eval_ds = self.test_ds
            self.name_ds = "test_set"
        else:
            self.eval_ds = self.valid_ds
            self.name_ds = "validation_set"

    def _get_target(self):
        if self.cfg.evaluation and self.cfg.evaluation.target:
            return self.cfg.evaluation.target
        return "host"

    def _get_interpreter(self, target):
        name_model = os.path.basename(self.quantized_model.model_path)
        return ai_runner_interp(target, name_model)
    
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

        # Create the directory where plots will be saved
        if os.path.exists(plots_dir):
            shutil.rmtree(plots_dir)
        os.makedirs(plots_dir)

        for c in list(metrics.keys()):
            
            # Plot the precision versus recall curve
            figure = plt.figure(figsize=(10, 10))
            plt.xlabel("recall")
            plt.ylabel("interpolated precision")
            plt.title("Class '{}' (AP = {:.2f})".
                        format(class_names[c], metrics[c].ap * 100))
            plt.plot(metrics[c].interpolated_precision, metrics[c].interpolated_recall)
            plt.grid()

            # Save the plot in the plots directory
            plt.savefig(f"{plots_dir}/{class_names[c]}.png")
            plt.close(figure)

    def _run_evaluate(self):
        """
        Runs the evaluation process and computes metrics.

        Returns:
            float: Accuracy of the quantized model on the evaluation dataset.
        """
        tf.print(f'[INFO] : Evaluating the quantized object detection model using {self.name_ds}...')
        target = self._get_target()
        ai_runner_interpreter = self._get_interpreter(target=target)
        input_details = self.quantized_model.get_input_details()[0]
        output_details = self.quantized_model.get_output_details()
        model_batch_size = input_details['shape_signature'][0]
        if model_batch_size != 1 and target == 'host':
            batch_size = 64
        else:
            batch_size = 1

        input_shape = tuple(input_details['shape'][1:])
        image_size = input_shape[:2]
        dataset_size = sum([x.shape[0] for x, _ in self.eval_ds])

        exmpl, _ = iter(self.eval_ds).next()
        batch_size = exmpl.shape[0]

        _, labels = iter(self.eval_ds).next()
        num_labels = int(tf.shape(labels)[1])

        cpp = self.cfg.postprocessing
        metrics_data = None
        num_detections = 0
        predictions_all = []
        images_full = []

        start_time = timer()
        coco_predictions = []

        for i, data in enumerate(tqdm.tqdm(self.eval_ds)):
            images, gt_labels = data
            batch_size = int(tf.shape(images)[0])

            input_index = input_details['index']
            tensor_shape = (batch_size,) + input_shape
            self.quantized_model.resize_tensor_input(input_index, tensor_shape)
            self.quantized_model.allocate_tensors()

            scale, zero_point = input_details['quantization']
            images_quant = images / scale + zero_point
            input_dtype = input_details['dtype']
            images_quant = tf.cast(images_quant, input_dtype)
            images_quant = tf.clip_by_value(images_quant, np.iinfo(input_dtype).min, np.iinfo(input_dtype).max)
            
            if "evaluation" in self.cfg and self.cfg.evaluation:
                if "gen_npy_input" in self.cfg.evaluation and self.cfg.evaluation.gen_npy_input==True: 
                    images_full.append(images)

            if target == 'host':
                self.quantized_model.set_tensor(input_index, images_quant)
                self.quantized_model.invoke()
            elif target in ['stedgeai_host', 'stedgeai_n6', 'stedgeai_h7p']:
                data_quant = ai_interp_input_quant(ai_runner_interpreter, images.numpy(), '.tflite')
                predictions = ai_runner_invoke(data_quant, ai_runner_interpreter)
                predictions = ai_interp_outputs_dequant(ai_runner_interpreter, predictions)
            else:
                raise RuntimeError(f"Unsupported target: {target}")
            
            if model_family(self.cfg.model.model_type) in ["ssd", "st_yoloxn"]:
                if target == 'host':
                    # Model outputs are scores, boxes and anchors.
                    predictions = (self.quantized_model.get_tensor(output_details[0]['index']),
                                   self.quantized_model.get_tensor(output_details[1]['index']),
                                   self.quantized_model.get_tensor(output_details[2]['index']))
            else:
                if target == 'host':
                    predictions = self.quantized_model.get_tensor(output_details[0]['index'])
                elif target in ['stedgeai_host', 'stedgeai_n6', 'stedgeai_h7p']:
                    predictions = predictions[0]
                    
            if "evaluation" in self.cfg and self.cfg.evaluation:
                if "gen_npy_output" in self.cfg.evaluation and self.cfg.evaluation.gen_npy_output==True:
                    predictions_all.append(predictions)

            # The TFLITE version of yolov8 has channel-first outputs
            if model_family(self.cfg.model.model_type) in ["yolov8n"]:
                predictions = tf.transpose(predictions, perm=[0, 2, 1])

            boxes, scores = get_detections(self.cfg, predictions, image_size)
            
            #==============================================================================================================================================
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



        
        # Saves evaluation dataset in a .npy
        if "evaluation" in self.cfg and self.cfg.evaluation:
            if "gen_npy_input" in self.cfg.evaluation and self.cfg.evaluation.gen_npy_input==True: 
                if "npy_in_name" in self.cfg.evaluation and self.cfg.evaluation.npy_in_name:
                    npy_in_name = self.cfg.evaluation.npy_in_name
                else:
                    npy_in_name = "unknown_npy_in_name"
                images_full = np.concatenate(images_full, axis=0)
                np.save(os.path.join(self.output_dir, f"{npy_in_name}.npy"), images_full)

        # Saves model output in a .npy
        if "evaluation" in self.cfg and self.cfg.evaluation:
            if "gen_npy_output" in self.cfg.evaluation and self.cfg.evaluation.gen_npy_output==True: 
                if "npy_out_name" in self.cfg.evaluation and self.cfg.evaluation.npy_out_name:
                    npy_out_name = self.cfg.evaluation.npy_out_name
                else:
                    npy_out_name = "unknown_npy_out_name"
                predictions_all = np.concatenate(predictions_all, axis=0)
                np.save(os.path.join(self.output_dir, f"{npy_out_name}.npy"), predictions_all)

        end_time = timer()
        eval_run_time = int(end_time - start_time)
        print("Evaluation run time: " + str(timedelta(seconds=eval_run_time)))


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
            log_to_file(self.output_dir, f"Quantized TFLite object detection model dataset used: {self.cfg.dataset.dataset_name}")
            model_type = "quantized"
            log_to_file(self.output_dir, f"{model_type}_model_AP_50_95: {ap_50_95:.4f}")
            log_to_file(self.output_dir, f"{model_type}_model_AP_50: {ap_50:.4f}")
            mlflow.log_metric(f"{model_type}_model_AP_50_95", round(100 * ap_50_95, 4))
            mlflow.log_metric(f"{model_type}_model_AP_50",    round(100 * ap_50,    4))
        #==============================================================================================================================================
        return {"ap_50_95": ap_50_95, "ap_50": ap_50}

    def evaluate(self):
        """
        Executes the full evaluation process.

        Returns:
            dict: Dictionary of evaluation metrics for each class.
        """
        self._prepare_evaluation()      # Prepare the evaluation process
        return self._run_evaluate()