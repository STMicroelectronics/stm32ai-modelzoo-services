# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/


from common.registries.dataset_registry import DATASET_WRAPPER_REGISTRY
from object_detection.tf.src.datasets.coco import load_coco_like
from object_detection.tf.src.datasets.pascal_voc import load_pascal_voc_like
from object_detection.tf.src.datasets.darknet_yolo import load_darknet_yolo_like
from object_detection.tf.src.datasets import prepare_kwargs_for_dataloader

__all__ = ['get_custom_dataset']

@DATASET_WRAPPER_REGISTRY.register(framework='tf', dataset_name='custom_dataset', use_case="object_detection")
def get_custom_dataset(cfg):

    # Get dataloader kwargs
    args = prepare_kwargs_for_dataloader(cfg)

    if cfg.dataset.format =="coco":
        dataloaders = load_coco_like(cfg=cfg, 
                                    image_size=args["image_size"],
                                    val_batch_size=args["val_batch_size"])
    elif cfg.dataset.format =="voc":
        # Creates datasets
        dataloaders = load_pascal_voc_like(cfg=cfg, 
                                        image_size=args["image_size"],
                                        val_batch_size=args["val_batch_size"])
    elif cfg.dataset.format =="darknet_yolo":
        # Creates datasets
        dataloaders = load_darknet_yolo_like(cfg=cfg, 
                                            image_size=args["image_size"],
                                            val_batch_size=args["val_batch_size"])
    else:
        raise ValueError(f"Unsupported dataset format: {cfg.dataset.format}. Supported formats are: 'coco', 'voc', 'darknet_yolo'.")

    return dataloaders

@DATASET_WRAPPER_REGISTRY.register(framework='tf', dataset_name='custom', use_case="object_detection")
def get_custom_dataset(cfg):

    # Get dataloader kwargs
    args = prepare_kwargs_for_dataloader(cfg)

    if cfg.dataset.format =="coco":
        dataloaders = load_coco_like(cfg=cfg, 
                                    image_size=args["image_size"],
                                    val_batch_size=args["val_batch_size"])
    elif cfg.dataset.format =="voc":
        # Creates datasets
        dataloaders = load_pascal_voc_like(cfg=cfg, 
                                        image_size=args["image_size"],
                                        val_batch_size=args["val_batch_size"])
    elif cfg.dataset.format =="darknet_yolo":
        # Creates datasets
        dataloaders = load_darknet_yolo_like(cfg=cfg, 
                                            image_size=args["image_size"],
                                            val_batch_size=args["val_batch_size"])
    else:
        raise ValueError(f"Unsupported dataset format: {cfg.dataset.format}. Supported formats are: 'coco', 'voc', 'darknet_yolo'.")

    return dataloaders
