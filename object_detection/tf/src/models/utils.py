#  /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022-2023 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
import tensorflow as tf
from omegaconf import DictConfig
from tensorflow.keras import layers

def prepare_kwargs_for_model(cfg: DictConfig):

    dropout = cfg.training.dropout if cfg.training and 'dropout' in cfg.training else None
    model_kwargs = {
        'pretrained': getattr(cfg.model, 'pretrained', True),
        'num_classes': getattr(cfg.dataset, 'num_classes', 80),
        'model_type': getattr(cfg.model, 'model_type', None),
        'width_mult': getattr(cfg.model, 'width_mult', None),
        'depth_mult': getattr(cfg.model, 'depth_mult', None),
        'input_shape': getattr(cfg.model, 'input_shape', None),
        'num_anchors': getattr(cfg.postprocessing, 'num_anchors', None),
        'dropout': dropout,
    }
    return model_kwargs


def model_family(model_type: str) -> str:
    if model_type in ("yolov2t", "st_yololcv1"):
        return "yolo"
    elif model_type in ("yolov8n", "yolov11n", "yolov5u"):
        return "yolov8n"
    elif model_type == "st_yoloxn":
        return "st_yoloxn"
    elif model_type in ("yolov4t", "yolov4"):
        return "yolov4"
    elif model_type == "st_yolod":
        return "st_yolod"
    elif model_type == "ssd":
        return "ssd"
    elif model_type == "yolo26n":
        return "yolo26n"
    else:
        raise ValueError(f"Internal error: unknown model type {model_type}")

