# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022-2023 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
import glob
import numpy as np
import tensorflow as tf
from pathlib import Path
from omegaconf import DictConfig
from object_detection.tf.src.datasets.utils import compute_labels_stats, compute_class_stats, \
                    load_coco_samples, load_subset_dataloaders
from munch import DefaultMunch

from hydra.core.hydra_config import HydraConfig

def load_coco_like(cfg: DictConfig,
                   image_size: tuple[int],
                   val_batch_size: int) -> dict:
    """
    Load a COCO-format dataset.

    This loader supports two COCO workflows:
      1) Official COCO layout when download_data=True:
         - train images:  <data_dir>/train2017
         - val images:    <data_dir>/val2017
         - annotations:   <data_dir>/annotations/instances_train2017.json
                          <data_dir>/annotations/instances_val2017.json

      2) Custom COCO layout when download_data=False:
         - train_images_path / train_annotations_path are mandatory
         - val_images_path / val_annotations_path are optional
         - test_images_path / test_annotations_path are required for evaluation-only mode

    The annotations of each split (train, val, test) are parsed once and kept in memory,
    they are fed to the data loaders without any intermediate file.

    Args:
        cfg (DictConfig): Configuration object containing dataset parameters including:
            - dataset.format: "coco"
            - dataset.dataset_name: Dataset name
            - dataset.class_names: List of class names to keep
            - dataset.download_data: Whether to use the official COCO layout
            - dataset.exclude_unlabeled: Whether to drop unlabeled samples
            - dataset.max_gt: Maximum number of ground-truth boxes kept per image
            - dataset.train_images_path: Path to training images
            - dataset.train_annotations_path: Path to training COCO JSON annotations
            - dataset.val_images_path: Path to validation images (optional)
            - dataset.val_annotations_path: Path to validation COCO JSON annotations (optional)
            - dataset.test_images_path: Path to test images (required for evaluation-only)
            - dataset.test_annotations_path: Path to test COCO JSON annotations (required for evaluation-only)
            - dataset.validation_split: Split ratio used only when no explicit validation set exists
            - dataset.seed: Random seed
            - operation_mode: One of the supported modes or chains
            - quantization.operating_mode: Optional mode modifier

    Returns:
        dict[str, tf.data.Dataset]:
            A dictionary containing the available TensorFlow datasets
            (training, validation, test, quantization, prediction) depending on the mode.
    """

    if not hasattr(cfg, 'operation_mode'):
        raise ValueError("cfg.operation_mode must be specified")

    mode_str = cfg.operation_mode.lower()

    mode_groups = DefaultMunch.fromDict({
        "training": ["training", "chain_tqeb", "chain_tqe", "model_search", "compression"],
        "evaluation": ["evaluation", "chain_tqeb", "chain_tqe", "chain_eqe", "chain_eqeb", "model_search", "compression"],
        "quantization": ["quantization", "chain_tqeb", "chain_tqe", "chain_eqe",
                         "chain_qb", "chain_eqeb", "chain_qd"],
        "benchmarking": ["benchmarking", "chain_tqeb", "chain_qb", "chain_eqeb"],
        "deployment": ["deployment", "chain_qd"],
        "prediction": ["prediction"],
        "compression": ["compression"]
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

    is_compression = is_mode_in_group("compression")
    is_training = is_mode_in_group("training") or is_compression
    is_evaluation = is_mode_in_group("evaluation") or is_compression
    is_quantization = is_mode_in_group("quantization")
    is_prediction = is_mode_in_group("prediction")

    # Verify required class names
    if not hasattr(cfg.dataset, 'class_names'):
        raise ValueError("Class names must be specified in cfg.dataset.class_names")

    dataset_format = getattr(cfg.dataset, "format", "").lower()

    # Common options for the annotations loading
    exclude_unlabeled = getattr(cfg.dataset, "exclude_unlabeled", False)
    max_gt = getattr(cfg.dataset, "max_gt", 20)

    class_names = getattr(cfg.dataset, 'class_names', None)

    # Samples (image paths and labels) of the 'train', 'val' and 'test' splits
    samples = {}

    def _load_split(split_name: str, images_path: str, annotations_file: str) -> None:
        print(f"Loading the {split_name} dataset annotations...")
        samples[split_name] = load_coco_samples(
            images_path=images_path,
            annotations_file=annotations_file,
            class_names=class_names,
            exclude_unlabeled_images=exclude_unlabeled,
            padded_labels_size=max_gt,
        )
        print(f"{split_name} dataset annotations loading completed.")

    if is_training or is_evaluation or is_compression:
        if dataset_format == "coco":
            download_data = getattr(cfg.dataset, "download_data", False)

            if is_training or is_compression:
                if download_data:
                    # Official COCO layout
                    if not hasattr(cfg.dataset, 'data_dir'):
                        raise ValueError(
                            "data_dir must be specified in cfg.dataset when download_data=True"
                        )

                    data_dir = cfg.dataset.data_dir
                    train_images = os.path.join(data_dir, 'train2017')
                    val_images = os.path.join(data_dir, 'val2017')
                    ann_dir = os.path.join(data_dir, 'annotations')

                    if (not os.path.exists(train_images) or
                        not os.path.exists(val_images) or
                        not os.path.exists(ann_dir)):
                        raise ValueError(
                            f"Downloaded COCO dataset structure not found in {data_dir}. "
                            f"Expected 'train2017', 'val2017', and 'annotations' directories."
                        )

                    cfg.dataset.train_images_path = train_images
                    cfg.dataset.val_images_path = val_images
                    cfg.dataset.train_annotations_path = os.path.join(
                        ann_dir, 'instances_train2017.json'
                    )
                    cfg.dataset.val_annotations_path = os.path.join(
                        ann_dir, 'instances_val2017.json'
                    )

                else:
                    # Custom COCO layout
                    if not getattr(cfg.dataset, 'train_images_path', None):
                        raise ValueError(
                            "For custom COCO (download_data=False) in training mode, "
                            "train_images_path must be specified in cfg.dataset"
                        )
                    if not getattr(cfg.dataset, 'train_annotations_path', None):
                        raise ValueError(
                            "For custom COCO (download_data=False) in training mode, "
                            "train_annotations_path must be specified in cfg.dataset"
                        )

                # =================================================  Train ==============================================
                _load_split("train", cfg.dataset.train_images_path, cfg.dataset.train_annotations_path)

                # ================================  Validation ==========================================
                # explicit validation only if val_* are provided
                if (getattr(cfg.dataset, 'val_images_path', None) and
                    getattr(cfg.dataset, 'val_annotations_path', None)):
                    _load_split("val", cfg.dataset.val_images_path, cfg.dataset.val_annotations_path)
                else:
                    print("Warning: Validation COCO paths not fully provided. "
                          "Will rely on validation_split or other logic in dataloaders.")

                # ===============================  Test ==========================================
                if (getattr(cfg.dataset, 'test_images_path', None) and
                    getattr(cfg.dataset, 'test_annotations_path', None)):
                    _load_split("test", cfg.dataset.test_images_path, cfg.dataset.test_annotations_path)

            if (not is_training) and is_evaluation:
                # Evaluation-only: only the test set is needed
                test_images = getattr(cfg.dataset, "test_images_path", None)
                test_ann = getattr(cfg.dataset, "test_annotations_path", None)

                if not test_images or not os.path.isdir(test_images):
                    raise ValueError(
                        "For COCO evaluation-only mode, 'dataset.test_images_path' must be defined "
                        "and point to a valid directory containing test images.")
                if not test_ann or not os.path.isfile(test_ann):
                    raise ValueError(
                        "For COCO evaluation-only mode, 'dataset.test_annotations_path' must be defined "
                        "and point to a valid COCO JSON annotations file.")

                _load_split("test", test_images, test_ann)

        else:
            raise ValueError(f"Unsupported dataset format '{dataset_format}' for training/evaluation mode.")

    if is_prediction:
        pred_path = getattr(cfg.dataset, 'prediction_path', None)
        if not pred_path:
            raise ValueError("cfg.dataset.prediction_path must be specified in prediction mode")
        if not os.path.exists(pred_path):
            raise ValueError(f"Prediction path {pred_path} does not exist")

    print("Loading datasets from the in-memory annotations...")

    return load_subset_dataloaders(
        cfg, is_training, is_evaluation,
        is_prediction, is_quantization,
        image_size=image_size, val_batch_size=val_batch_size,
        samples=samples,
    )
