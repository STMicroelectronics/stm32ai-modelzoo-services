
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
from pathlib import Path
import numpy as np
import tqdm
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import mlflow
import onnx
import onnxruntime
import tensorflow as tf
import matplotlib.pyplot as plt
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from timeit import default_timer as timer
from datetime import timedelta
from tabulate import tabulate
from faster_coco_eval import COCO, COCOeval_faster

from object_detection.tf.src.postprocessing import get_detections, generate_ssd_priors, convert_locations_to_boxes, nms_box_filtering
from object_detection.tf.src.models import model_family
from object_detection.tf.src.utils import ai_runner_invoke
from object_detection.tf.src.utils import calculate_average_metrics
from common.evaluation import model_is_quantized
from common.utils import (
    ai_runner_interp, ai_interp_input_quant, ai_interp_outputs_dequant, log_to_file
)  # Common utilities for evaluation and visualization


class ONNXModelEvaluator:
    """
    A class to evaluate ONNX object detection models.

    Args:
        cfg (DictConfig): Configuration object for evaluation.
        model (onnxruntime.InferenceSession): The ONNX InferenceSession object.
        dataloaders (dict): Dictionary containing datasets for testing and validation.
    """
    def __init__(self, cfg: DictConfig, model: onnxruntime.InferenceSession,
                 dataloaders: dict = None):
        self.cfg = cfg
        self.model = model
        self.test_ds = dataloaders['test']
        self.valid_ds = dataloaders['valid']
        self.test_gt = dataloaders.get('test_gt')
        self.output_dir = HydraConfig.get().runtime.output_dir
        self.class_names = cfg.dataset.class_names
        self.eval_ds = None
        self.name_ds = None

    def _prepare_evaluation(self):
        """
        Prepares the evaluation process by selecting the appropriate dataset.
        """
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
        name_model = os.path.basename(self.model.model_path)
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
        self._prepare_evaluation()
        tf.print(f'[INFO] : Evaluating the ONNX object detection model using {self.name_ds}...')
        target = self._get_target()
        input_pos = getattr(self.cfg.evaluation, 'input_chpos', 'chlast') if hasattr(self.cfg, 'evaluation') else 'chlast'
        output_pos = getattr(self.cfg.evaluation, 'input_chpos', 'chlast') if hasattr(self.cfg, 'evaluation') else 'chlast'
        ai_runner_interpreter = self._get_interpreter(target=target)

        # Load and parse ONNX model file (optional, for validation or info)
        model_path = getattr(self.model, "model_path", None)
        if model_path:
            onx = onnx.load(model_path)
            # ensure the model file is not corrupted or invalid
            onnx.checker.check_model(onx)

        input_shape = self.model.get_inputs()[0].shape  # e.g. [batch, channels, height, width] or similar

        model_batch_size = input_shape[0]
        if model_batch_size != 1 and target == 'host':
            batch_size = 64
        else:
            batch_size = 1

        # Adjust input shape for image size (assuming channels first for ONNX)
        # We expect image_size = [height, width]
        # Depending on framework, transpose may be needed in preprocessing
        image_size = [input_shape[2], input_shape[3]] if len(input_shape) == 4 else [input_shape[1], input_shape[2]]

        if self.cfg.model.framework == "torch":
            dataset_size = len(self.eval_ds.dataset)
        else:
            dataset_size = sum([x.shape[0] for x, _ in self.eval_ds])

        if self.cfg.model.framework == "torch":
            batch_size = self.eval_ds.batch_size
        else:
            exmpl, _ = iter(self.eval_ds).next()
            batch_size = exmpl.shape[0]

        if self.cfg.model.framework == "torch":
            if model_family(self.cfg.model.model_type) == "st_yolod":
                ds = self.eval_ds.dataset
                _, labels, _, _ = ds[0]
                num_labels = int(labels.shape[0])
            if model_family(self.cfg.model.model_type) == "ssd":
                ds = self.eval_ds.dataset
                _, _, labels = ds[0]
                num_labels = int(labels.shape[0])
            num_labels = min(num_labels, 100)
            num_labels = max(num_labels, 1)  # Ensure at least one label to avoid zero-dimension issues
        else:
            _, labels = iter(self.eval_ds).next()
            num_labels = int(tf.shape(labels)[1])
            num_labels = min(num_labels, 100)
            num_labels = max(num_labels, 1)  # Ensure at least one label to avoid zero-dimension issues
        

        cpp = self.cfg.postprocessing
        coco_predictions = []

        # For COCO datasets, the model outputs contiguous class indices (0..N-1),
        # but the official COCO category IDs are non-contiguous (1..90 with gaps).
        # Build a mapping contiguous_index -> real COCO category id from the GT json
        # so predicted category IDs line up with the ground-truth categories.
        coco_cat_id_map = None
        if self.cfg.dataset.format == "coco":
            if self.cfg.dataset.test_images_path:
                _gt_for_cats = self.cfg.dataset.test_annotations_path
            elif self.cfg.dataset.valid_images_path:
                _gt_for_cats = self.cfg.dataset.valid_annotations_path
            else:
                _gt_for_cats = self.cfg.dataset.train_annotations_path
            if _gt_for_cats and os.path.isfile(_gt_for_cats):
                with open(_gt_for_cats, "r") as _f:
                    _cats = json.load(_f).get("categories", [])
                _sorted_ids = sorted(c["id"] for c in _cats)
                coco_cat_id_map = {i: cid for i, cid in enumerate(_sorted_ids)}

        start_time = timer()
        # COCO ground-truth accumulators
        coco_images = []
        coco_annotations = []
        ann_id = 1

        for i, data in enumerate(tqdm.tqdm(self.eval_ds)):
            if self.cfg.model.framework == "torch":
                if model_family(self.cfg.model.model_type) == "st_yolod":
                    images, gt_labels, info, ids = data
                    images_np = images.cpu().numpy()
                    orig_widths = info[1].cpu().numpy()
                    orig_heights = info[0].cpu().numpy()

                    gt_labels = gt_labels.cpu().numpy() 
                    ids = ids.cpu().numpy()
                    # gt_labels shape: (batch, num_labels, 5) [class_id, x_center, y_center, width, height]
                    gt_labels = gt_labels.copy()
                    x_center = gt_labels[..., 1]
                    y_center = gt_labels[..., 2]
                    w        = gt_labels[..., 3]
                    h        = gt_labels[..., 4]

                    x_min = x_center - w / 2.0
                    y_min = y_center - h / 2.0
                    x_max = x_center + w / 2.0
                    y_max = y_center + h / 2.0


                    # Build layout: [img_id, img_width, img_height, class_id, x_min, y_min, x_max, y_max]
                    new_labels = np.zeros((*gt_labels.shape[:2], 8), dtype=np.float32)
                    new_labels[..., 0] = ids.reshape(-1, 1)
                    new_labels[..., 1] = orig_widths.reshape(-1, 1)  # orig_w  (info shape: [batch, 2] -> [h, w])
                    aaa = new_labels[..., 1]
                    new_labels[..., 2] = orig_heights.reshape(-1, 1)  # orig_h
                    new_labels[..., 3] = gt_labels[..., 0]
                    new_labels[..., 4] = x_min
                    new_labels[..., 5] = y_min
                    new_labels[..., 6] = x_max
                    new_labels[..., 7] = y_max
                    gt_labels = new_labels
                if model_family(self.cfg.model.model_type) == "ssd":
                    # The DataLoader returns encoded boxes (MatchPrior targets), not raw GT.
                    # Fetching raw GT directly from the dataset using get_annotation().
                    images, _, _ = data  # Ignore encoded boxes/classes from DataLoader
                    images_np = images.cpu().numpy()
                    
                    dataset = self.eval_ds.dataset
                    current_batch_size = images.shape[0]
                    
                    # Detect dataset type (VOC vs COCO)
                    dataset_name = str(getattr(self.cfg.dataset, "dataset_name", "") or "").lower()
                    is_coco = "coco" in dataset_name
                    
                    # Initialize GT labels (class_id, x1, y1, x2, y2) with zeros
                    #gt_labels = np.zeros((current_batch_size, num_labels, 5), dtype=np.float32)
                    # Build layout: [img_id, img_width, img_height, class_id, x_min, y_min, x_max, y_max]
                    gt_labels = np.zeros((current_batch_size, num_labels, 8), dtype=np.float32)


                    for b in range(current_batch_size):
                        idx = i * batch_size + b
                        if idx < len(dataset):
                            # Fetch raw annotation
                            if hasattr(dataset, 'get_annotation'):
                                annotation_result = dataset.get_annotation(idx)
                                
                                if is_coco:
                                    # COCO returns: (image_id, (image, boxes, labels))
                                    _, (_, gt_boxes, gt_classes) = annotation_result
                                    is_difficult = np.zeros(len(gt_classes), dtype=np.uint8)  # COCO has no difficult flag
                                else:
                                    # VOC returns: (image_id, (boxes, labels, is_difficult))
                                    _, (gt_boxes, gt_classes, is_difficult) = annotation_result
                                
                                # Filter difficult examples (VOC only)
                                if not is_coco and hasattr(dataset, 'keep_difficult') and not dataset.keep_difficult:
                                    keep_mask = is_difficult == 0
                                    gt_boxes = gt_boxes[keep_mask]
                                    gt_classes = gt_classes[keep_mask]
                                
                                n_objs = min(len(gt_boxes), num_labels)
                                if n_objs > 0:
                                    # Get original image size for scaling
                                    image_id = dataset.ids[idx]
                                    if hasattr(dataset, '_read_image'):
                                        orig_image = dataset._read_image(image_id)
                                        orig_h, orig_w = orig_image.shape[:2]
                                    elif hasattr(dataset, 'get_image'):
                                        orig_image = dataset.get_image(idx)
                                        orig_h, orig_w = orig_image.shape[:2]
                                    else:
                                        # assume GT is already in correct scale
                                        orig_h, orig_w = image_size[0], image_size[1]

                                    if self.cfg.dataset.format == "voc":
                                        # Accumulate COCO-format ground truth from VOC annotations.
                                        # Boxes are kept in original image scale (x_min, y_min, x_max, y_max).
                                        coco_images.append({
                                            "id": int(idx),
                                            "width": int(orig_w),
                                            "height": int(orig_h),
                                            "file_name": f"{image_id}.jpg",
                                        })
                                        for oi in range(n_objs):
                                            bx1, by1, bx2, by2 = [float(v) for v in gt_boxes[oi]]
                                            bw = bx2 - bx1
                                            bh = by2 - by1
                                            coco_annotations.append({
                                                "id": ann_id,
                                                "image_id": int(idx),
                                                "category_id": int(gt_classes[oi]),
                                                "bbox": [round(bx1, 2), round(by1, 2), round(bw, 2), round(bh, 2)],
                                                "area": round(bw * bh, 2),
                                                "iscrowd": 0,
                                            })
                                            ann_id += 1

                                    if self.cfg.dataset.format == "coco":
                                        gt_labels[b, :n_objs, 0] = image_id
                                    else:
                                        gt_labels[b, :n_objs, 0] = idx
                                    gt_labels[b, :n_objs, 1] = orig_w
                                    gt_labels[b, :n_objs, 2] = orig_h
                                    
                                    # Classes: 1-based to 0-based (for metrics)
                                    gt_labels[b, :n_objs, 3] = gt_classes[:n_objs] - 1 # Should be 1 based for coco
                                    
                                    # Boxes: Scale from original image size to model input size
                                    scaled_boxes = gt_boxes[:n_objs].astype(np.float32).copy()
                                    #scaled_boxes[:, [0, 2]] *= (image_size[1] / orig_w)  # x coords
                                    #scaled_boxes[:, [1, 3]] *= (image_size[0] / orig_h)  # y coords
                                    gt_labels[b, :n_objs, 4:] = scaled_boxes

            else:
                images, gt_labels = data
                gt_labels = gt_labels.numpy()  # Convert to numpy for easier manipulation
                images_np = images.numpy()

            # Preprocessing: transpose if needed (e.g. channel last to channel first)
            if self.cfg.model.framework == "tf":
                if input_pos == "chfirst" or target == 'host':
                    # The transpose is doing chlast -> chfirst as the host model is onnx channel first
                    images_np = np.transpose(images_np, (0, 3, 1, 2))
            elif self.cfg.model.framework == "torch":
                if input_pos == "chlast" and target != 'host':
                    # The transpose is doing chfirst -> chlast as the model will expect channel last on target
                    images_np = np.transpose(images_np, (0, 2, 3, 1))

            # Run inference
            if model_batch_size != 1:
                if target == 'host':
                    predictions = self.model.run([o.name for o in self.model.get_outputs()], {self.model.get_inputs()[0].name: images_np})
                elif target in ['stedgeai_host', 'stedgeai_n6', 'stedgeai_h7p']:
                    data_quant = ai_interp_input_quant(ai_runner_interpreter, images_np, '.onnx')
                    predictions = ai_runner_invoke(data_quant, ai_runner_interpreter)
                    predictions = ai_interp_outputs_dequant(ai_runner_interpreter, predictions)
                else:
                    raise RuntimeError(f"Unsupported target: {target}")
            else:
                results = []
                for img in images_np:  # img shape: (3, H, W)
                    img = np.expand_dims(img, axis=0)  # Add batch dimension
                    if target == 'host':
                        pred = self.model.run([o.name for o in self.model.get_outputs()], {self.model.get_inputs()[0].name: img})
                    elif target in ['stedgeai_host', 'stedgeai_n6', 'stedgeai_h7p']:
                        data_quant = ai_interp_input_quant(ai_runner_interpreter, img, '.onnx')
                        pred = ai_runner_invoke(data_quant, ai_runner_interpreter)
                        pred = ai_interp_outputs_dequant(ai_runner_interpreter, pred)
                    else:
                        raise RuntimeError(f"Unsupported target: {target}")
                    results.append(pred)
                n_outputs = len(results[0])
                if n_outputs == 1:
                    predictions = [np.concatenate([results[j][0] for j in range(len(results))], axis=0)]
                else:
                    if model_family(self.cfg.model.model_type) == "ssd":
                    
                        classes_list = [results[j][0] for j in range(len(results))]
                        boxes_list   = [results[j][1] for j in range(len(results))]

                        classes_concat = np.concatenate(classes_list, axis=0)  # (N_imgs, 3000, 21)
                        boxes_concat   = np.concatenate(boxes_list,   axis=0)  # (N_imgs, 3000, 4)

                        predictions = [classes_concat, boxes_concat]
                    else:
                        raise RuntimeError("ONNX evaluator currently supports only SSD models with multiple outputs.") 

            # Here we consider that the post processing is always expecting chlast data
            # If the user declares that output will be chfirst, a transpose of the output is needed else
            # the compiler will have added a transpose in the onnx model
            if self.cfg.model.framework == "tf":
                if output_pos == "chfirst" or target == 'host':
                    for idx in range(len(predictions)):
                        if len(predictions[idx].shape) == 3:
                            predictions[idx] = tf.transpose(predictions[idx], perm=[0, 2, 1]).numpy()
                        elif len(predictions[idx].shape) == 4:
                            predictions[idx] = tf.transpose(predictions[idx], perm=[0, 2, 3, 1]).numpy()

            if len(predictions) == 1:
                predictions = predictions[0]

            # Decode the predictions
            # Pierre: without the following transpose I was not able to evaluate channel first onnx model 
            # to be validated by the corresponding user story assignee 
            #predictions = [np.transpose(e, [0, 2, 3, 1]) for e in predictions] # pde proposal
            boxes, scores = get_detections(self.cfg, predictions, image_size)

            # Apply NMS to obtain final per-image detections.
            # Use a very low score threshold so all predictions are kept for
            # the COCO precision-recall sweep (COCOeval handles thresholding
            # internally across [0.01 … 0.99]).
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
                img_w_og = batch_img_widths[b] 
                img_h_og = batch_img_heights[b]
                for d in range(nmsed_boxes.shape[1]):
                    score = float(nmsed_scores[b, d])
                    if score == 0.0:
                        continue
                    x1_n, y1_n, x2_n, y2_n = nmsed_boxes[b, d]

                    if not self.cfg.model.framework == "torch":
                        cat_id = int(nmsed_classes[b, d]) + 1
                        #cat_id = coco_cat_id_map[cat_idx] if coco_cat_id_map is not None else cat_idx + 1  # real COCO category id
                    
                        coco_predictions.append({
                            "image_id": img_id,
                            "category_id": cat_id,  # 1-based to match GT
                            "bbox": [
                                round(float(x1_n) * img_w_og, 2),
                                round(float(y1_n) * img_h_og, 2),
                                round(float(x2_n - x1_n) * img_w_og, 2),
                                round(float(y2_n - y1_n) * img_h_og, 2),
                            ],
                            "score": round(score, 4),
                        })
                    else:
                        cat_idx = int(nmsed_classes[b, d])
                        cat_id = coco_cat_id_map[cat_idx] if coco_cat_id_map is not None else cat_idx + 1  # real COCO category id (contiguous index -> COCO id)
                        if model_family(self.cfg.model.model_type) == "st_yolod":
                            r = min(img_w_model / img_w_og, img_h_model / img_h_og)
                            coco_predictions.append({
                                "image_id": img_id,
                                "category_id": cat_id, # COCO category IDs are 1-based
                                "bbox": [
                                    round(float(x1_n) / r * img_w_model , 2),
                                    round(float(y1_n) / r * img_h_model , 2),
                                    round(float((x2_n - x1_n)) / r * img_w_model, 2),
                                    round(float((y2_n - y1_n)) / r * img_h_model, 2),
                                ],
                                "score": round(score, 4),
                            })
                        else:
                            coco_predictions.append({
                                "image_id": img_id,
                                "category_id": cat_id, # COCO category IDs are 1-based
                                "bbox": [
                                    round(float(x1_n) * img_w_og, 2),
                                    round(float(y1_n) * img_h_og, 2),
                                    round(float((x2_n - x1_n)) * img_w_og, 2),
                                    round(float((y2_n - y1_n)) * img_h_og, 2),
                                ],
                                "score": round(score, 4),
                            })

        end_time = timer()
        eval_run_time = int(end_time - start_time)
        print("Evaluation run time: " + str(timedelta(seconds=eval_run_time)))

        # Build COCO ground truth for VOC datasets so COCOeval can be run.
        voc_gt_dict = None
        if self.cfg.dataset.format == "voc" and self.cfg.model.framework == "torch":
            voc_gt_dict = {
                "images": coco_images,
                "annotations": coco_annotations,
                "categories": [
                    {"id": ci+1, "name": name} for ci, name in enumerate(self.class_names)
                ],
            }
            print(f"VOC ground truth built in memory "
                  f"({len(coco_images)} images, {len(coco_annotations)} annotations)")

        # Save COCO predictions JSON
        coco_pred_path = os.path.join(self.output_dir, "coco_pred_tmp.json")
        """with open(coco_pred_path, "w") as f:
            json.dump(coco_predictions, f, indent=2)
        print(f"COCO predictions saved to {coco_pred_path} ({len(coco_predictions)} detections)")"""
        # The ground truth of TensorFlow datasets is provided by the data loaders
        gt_dict = None
        if self.cfg.model.framework == "torch":
            if self.cfg.dataset.format == "coco":
                if self.cfg.dataset.test_images_path:
                    gt_json_path = self.cfg.dataset.test_annotations_path
                elif not self.cfg.dataset.test_images_path and self.cfg.dataset.valid_images_path:
                    gt_json_path = self.cfg.dataset.valid_annotations_path
                else:
                    gt_json_path = self.cfg.dataset.train_annotations_path

                if os.path.isfile(gt_json_path):
                    with open(gt_json_path, "r") as f:
                        gt_dict = json.load(f)
                else:
                    print(f"[WARN] GT file not found at '{gt_json_path}'.")
            else:
                gt_dict = voc_gt_dict
        else:
            gt_dict = self.test_gt

        # --- COCO mAP evaluation via faster_coco_eval ---
        ap_50_95=0
        ap_50=0
        if not coco_predictions:
            print("[WARN] No predictions — skipping COCO evaluation.")
        elif gt_dict is None:
            print("[WARN] No ground truth available — skipping COCO evaluation.")
        else:
            coco_gt = COCO()
            coco_gt.dataset = gt_dict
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

            model_type = "quantized" if model_is_quantized(model_path) else "float"
            log_to_file(self.output_dir, f"{model_type}_model_AP_50_95: {ap_50_95:.4f}")
            log_to_file(self.output_dir, f"{model_type}_model_AP_50: {ap_50:.4f}")
            mlflow.log_metric(f"{model_type}_model_AP_50_95", round(100 * ap_50_95, 4))
            mlflow.log_metric(f"{model_type}_model_AP_50",    round(100 * ap_50,    4))

        log_to_file(self.output_dir, f"ONNX object detection model dataset used: {self.cfg.dataset.dataset_name}")
        return {"ap_50_95": ap_50_95, "ap_50": ap_50}



    def evaluate(self):
        """
        Executes the full evaluation process.

        Returns:
            dict: Dictionary of evaluation metrics for each class.
        """
        self._prepare_evaluation()
        return self._run_evaluate()