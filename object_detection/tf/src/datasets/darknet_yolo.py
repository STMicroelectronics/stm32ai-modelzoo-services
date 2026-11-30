# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022-2023 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
import numpy as np
import tensorflow as tf
from pathlib import Path
from omegaconf import DictConfig
from object_detection.tf.src.datasets.utils import compute_labels_stats, compute_class_stats, \
                                        load_darknet_samples, load_subset_dataloaders                   
from munch import DefaultMunch

def load_darknet_yolo_like(cfg: DictConfig,
                           image_size: tuple[int],
                           val_batch_size: int) -> dict:
    """
    Load a Darknet YOLO-format dataset.

    This loader supports datasets where raw images remain in the source image directory/directories
    and YOLO .txt labels remain in the corresponding annotation directories.

    The labels of each split (train, val, test) are parsed once and kept in memory,
    they are fed to the data loaders without any intermediate file.

    Supported layouts:
      1) Separate images/annotations directories
      2) Same directory for images and annotations

    Supported modes:
      - Training:
          * train_images_path + train_annotations_path are required
          * optional explicit validation:
              - val_images_path + val_annotations_path
          * optional explicit test:
              - test_images_path + test_annotations_path

      - Evaluation-only:
          * test_images_path + test_annotations_path are required

    Args:
        cfg (DictConfig): Configuration object containing dataset parameters including:
            - dataset.format: "darknet_yolo"
            - dataset.dataset_name: Dataset name <darknet_yolo>
            - dataset.class_names: List of class names to use
            - dataset.exclude_unlabeled: Whether to drop unlabeled samples
            - dataset.max_gt: Maximum number of ground-truth boxes kept per image
            - dataset.train_images_path: Path to training images
            - dataset.train_annotations_path: Path to training YOLO .txt labels
            - dataset.val_images_path: Path to validation images (optional)
            - dataset.val_annotations_path: Path to validation YOLO .txt labels (optional)
            - dataset.test_images_path: Path to test images (required for evaluation-only)
            - dataset.test_annotations_path: Path to test YOLO .txt labels (required for evaluation-only)
            - dataset.validation_split: Ratio used when no explicit validation set is available
            - dataset.seed: Random seed
            - operation_mode: One of the supported modes or chains
            - quantization.operating_mode: Optional mode modifier

    Returns:
        dict[str, tf.data.Dataset]:
            A dictionary containing the available TensorFlow datasets
            (training, validation, test, quantization, prediction) depending on the mode.
    """

    if not hasattr(cfg, "operation_mode"):
        raise ValueError("cfg.operation_mode must be specified")

    if getattr(cfg.dataset, "download_data", False):
        raise NotImplementedError("Downloading dataset is unsupported for Darknet YOLO format.")

    mode_str = cfg.operation_mode.lower()

    mode_groups = DefaultMunch.fromDict({
        "training": ["training", "chain_tqeb", "chain_tqe", "model_search", "compression"],
        "evaluation": ["evaluation", "chain_tqeb", "chain_tqe", "chain_eqe", "chain_eqeb", "model_search", "compression"],
        "quantization": ["quantization", "chain_tqeb", "chain_tqe", "chain_eqe", "chain_qb", "chain_eqeb", "chain_qd"],
        "benchmarking": ["benchmarking", "chain_tqeb", "chain_qb", "chain_eqeb"],
        "deployment": ["deployment", "chain_qd"],
        "prediction": ["prediction"],
        "compression": ["compression"],
    })

    # Conditional addition based on cfg.quantization.operating_mode
    operating_mode = getattr(cfg.quantization, "operating_mode", None)
    
    # Mapping of operating_mode prefix -> items to add to the "evaluation" group
    operating_mode_additions = {
        "full_auto": ["quantization", "chain_qd", "chain_qb"],
        "calib_dataset_search": ["quantization"],
    }
    
    if operating_mode is not None:
        for mode_prefix, additional_items in operating_mode_additions.items():
            if operating_mode.startswith(mode_prefix):
                for item in additional_items:
                    if item not in mode_groups.evaluation:
                        mode_groups.evaluation.append(item)
                break  # stop once a matching mode is found

    def is_mode_in_group(group_name: str) -> bool:
        return mode_str in mode_groups.get(group_name, [])

    def _validate_dir(path: str, desc: str) -> None:
        if not path or not os.path.isdir(path):
            raise ValueError(f"{desc} must be defined and point to a valid directory.")

    is_training = is_mode_in_group("training")
    is_evaluation = is_mode_in_group("evaluation")
    is_quantization = is_mode_in_group("quantization")
    is_prediction = is_mode_in_group("prediction")

    if not hasattr(cfg.dataset, "class_names"):
        raise ValueError("Class names must be specified in cfg.dataset.class_names")

    dataset_format = getattr(cfg.dataset, "format", "").lower()

    exclude_unlabeled = getattr(cfg.dataset, "exclude_unlabeled", False)
    max_gt = getattr(cfg.dataset, "max_gt", 20)

    class_names = getattr(cfg.dataset, "class_names", None)

    # Samples (image paths and labels) of the 'train', 'val' and 'test' splits
    samples = {}

    def _load_split(split_name: str, images_path: str, annotations_path: str) -> None:
        print(f"Loading the {split_name} dataset annotations...")
        samples[split_name] = load_darknet_samples(
            dataset_path=images_path,
            annotations_path=annotations_path,
            class_names=class_names,
            exclude_unlabeled_images=exclude_unlabeled,
            padded_labels_size=max_gt,
        )
        print(f"{split_name} dataset annotations loading completed.")

    if is_training or is_evaluation:
        if dataset_format == "darknet_yolo":
            if is_training:
                train_images = getattr(cfg.dataset, "train_images_path", None)
                train_annotations = getattr(cfg.dataset, "train_annotations_path", None)
                _validate_dir(train_images, "dataset.train_images_path")
                _validate_dir(train_annotations, "dataset.train_annotations_path")

                val_images = getattr(cfg.dataset, "val_images_path", None)
                val_annotations = getattr(cfg.dataset, "val_annotations_path", None)
                has_val = bool(val_images and val_annotations)
                if has_val:
                    _validate_dir(val_images, "dataset.val_images_path")
                    _validate_dir(val_annotations, "dataset.val_annotations_path")

                test_images = getattr(cfg.dataset, "test_images_path", None)
                test_annotations = getattr(cfg.dataset, "test_annotations_path", None)
                has_test = bool(test_images and test_annotations)
                if has_test:
                    _validate_dir(test_images, "dataset.test_images_path")
                    _validate_dir(test_annotations, "dataset.test_annotations_path")

                _load_split("train", train_images, train_annotations)
                if has_val:
                    _load_split("val", val_images, val_annotations)
                if has_test:
                    _load_split("test", test_images, test_annotations)

            if (not is_training) and is_evaluation:
                test_images = getattr(cfg.dataset, "test_images_path", None)
                test_annotations = getattr(cfg.dataset, "test_annotations_path", None)
                _validate_dir(test_images, "dataset.test_images_path")
                _validate_dir(test_annotations, "dataset.test_annotations_path")

                _load_split("test", test_images, test_annotations)

        else:
            raise ValueError(f"Unsupported dataset format '{dataset_format}' for training/evaluation mode.")

    if is_prediction:
        pred_path = getattr(cfg.dataset, "prediction_path", None)
        if not pred_path:
            raise ValueError("cfg.dataset.prediction_path must be specified in prediction mode")
        if not os.path.exists(pred_path):
            raise ValueError(f"Prediction path {pred_path} does not exist")
            
    return load_subset_dataloaders(
        cfg, is_training, is_evaluation, is_prediction, is_quantization,
        image_size=image_size, val_batch_size=val_batch_size,
        samples=samples
    )
