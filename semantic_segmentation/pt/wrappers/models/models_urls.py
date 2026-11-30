# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2024-2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
from pathlib import Path
from common.utils import CHECKPOINTS_USED_STORAGE


CHECKPOINT_STORAGE_URL_SEMSEG=os.path.join(CHECKPOINTS_USED_STORAGE, "semantic_segmentation/checkpoints/")

PRETRAINED_MODEL_URLS = {
    ############# cocostuff pretrained weights #############
    "stdcv1_pt_cocostuff_3x640x640_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_3x640x640_float32.onnx"),
    "stdcv1_pt_cocostuff_3x352x352_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_3x352x352_float32.onnx"),
    "stdcv1_pt_cocostuff_3x320x320_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_3x320x320_float32.onnx"),
    "stdcv1_pt_cocostuff_3x256x256_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_3x256x256_float32.onnx"),

    "st_stdcv1_pt_cocostuff_3x640x640_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_3x640x640_float32.onnx"),
    "st_stdcv1_pt_cocostuff_3x352x352_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_3x352x352_float32.onnx"),
    "st_stdcv1_pt_cocostuff_3x320x320_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_3x320x320_float32.onnx"),
    "st_stdcv1_pt_cocostuff_3x256x256_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_3x256x256_float32.onnx"),

    "bisenetv2_pt_cocostuff_3x640x640_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_3x640x640_float32.onnx"),
    "bisenetv2_pt_cocostuff_3x352x352_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_3x352x352_float32.onnx"),
    "bisenetv2_pt_cocostuff_3x320x320_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_3x320x320_float32.onnx"),
    "bisenetv2_pt_cocostuff_3x256x256_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_3x256x256_float32.onnx"),

    ############# cocostuff-person pretrained weights #############
    "stdcv1_pt_cocostuff_person_3x640x640_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_person_3x640x640_float32.onnx"),
    "stdcv1_pt_cocostuff_person_3x352x352_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_person_3x352x352_float32.onnx"),
    "stdcv1_pt_cocostuff_person_3x320x320_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_person_3x320x320_float32.onnx"),
    "stdcv1_pt_cocostuff_person_3x256x256_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_person_3x256x256_float32.onnx"),

    "st_stdcv1_pt_cocostuff_person_3x640x640_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_person_3x640x640_float32.onnx"),
    "st_stdcv1_pt_cocostuff_person_3x352x352_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_person_3x352x352_float32.onnx"),
    "st_stdcv1_pt_cocostuff_person_3x320x320_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_person_3x320x320_float32.onnx"),
    "st_stdcv1_pt_cocostuff_person_3x256x256_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_person_3x256x256_float32.onnx"),

    "bisenetv2_pt_cocostuff_person_3x640x640_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_person_3x640x640_float32.onnx"),
    "bisenetv2_pt_cocostuff_person_3x352x352_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_person_3x352x352_float32.onnx"),
    "bisenetv2_pt_cocostuff_person_3x320x320_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_person_3x320x320_float32.onnx"),
    "bisenetv2_pt_cocostuff_person_3x256x256_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_person_3x256x256_float32.onnx"),

    ############# cocostuff W8A8 PTQ #############
    "stdcv1_pt_cocostuff_3x640x640_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_3x640x640_w8a8_ptq.onnx"),
    "stdcv1_pt_cocostuff_3x352x352_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_3x352x352_w8a8_ptq.onnx"),
    "stdcv1_pt_cocostuff_3x320x320_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_3x320x320_w8a8_ptq.onnx"),
    "stdcv1_pt_cocostuff_3x256x256_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_3x256x256_w8a8_ptq.onnx"),

    "st_stdcv1_pt_cocostuff_3x640x640_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_3x640x640_w8a8_ptq.onnx"),
    "st_stdcv1_pt_cocostuff_3x352x352_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_3x352x352_w8a8_ptq.onnx"),
    "st_stdcv1_pt_cocostuff_3x320x320_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_3x320x320_w8a8_ptq.onnx"),
    "st_stdcv1_pt_cocostuff_3x256x256_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_3x256x256_w8a8_ptq.onnx"),

    "bisenetv2_pt_cocostuff_3x640x640_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_3x640x640_w8a8_ptq.onnx"),
    "bisenetv2_pt_cocostuff_3x352x352_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_3x352x352_w8a8_ptq.onnx"),
    "bisenetv2_pt_cocostuff_3x320x320_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_3x320x320_w8a8_ptq.onnx"),
    "bisenetv2_pt_cocostuff_3x256x256_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_3x256x256_w8a8_ptq.onnx"),

    ############# cocostuff-person W8A8 PTQ #############
    "stdcv1_pt_cocostuff_person_3x640x640_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_person_3x640x640_w8a8_ptq.onnx"),
    "stdcv1_pt_cocostuff_person_3x352x352_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_person_3x352x352_w8a8_ptq.onnx"),
    "stdcv1_pt_cocostuff_person_3x320x320_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_person_3x320x320_w8a8_ptq.onnx"),
    "stdcv1_pt_cocostuff_person_3x256x256_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_person_3x256x256_w8a8_ptq.onnx"),

    "st_stdcv1_pt_cocostuff_person_3x640x640_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_person_3x640x640_w8a8_ptq.onnx"),
    "st_stdcv1_pt_cocostuff_person_3x352x352_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_person_3x352x352_w8a8_ptq.onnx"),
    "st_stdcv1_pt_cocostuff_person_3x320x320_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_person_3x320x320_w8a8_ptq.onnx"),
    "st_stdcv1_pt_cocostuff_person_3x256x256_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_person_3x256x256_w8a8_ptq.onnx"),

    "bisenetv2_pt_cocostuff_person_3x640x640_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_person_3x640x640_w8a8_ptq.onnx"),
    "bisenetv2_pt_cocostuff_person_3x352x352_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_person_3x352x352_w8a8_ptq.onnx"),
    "bisenetv2_pt_cocostuff_person_3x320x320_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_person_3x320x320_w8a8_ptq.onnx"),
    "bisenetv2_pt_cocostuff_person_3x256x256_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_person_3x256x256_w8a8_ptq.onnx"),

    ############# cocostuff W4W8A8 PTQ #############
    "stdcv1_pt_cocostuff_3x352x352_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_3x352x352_w4w8a8_ptq.onnx"),
    "stdcv1_pt_cocostuff_3x320x320_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_3x320x320_w4w8a8_ptq.onnx"),
    "stdcv1_pt_cocostuff_3x256x256_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_3x256x256_w4w8a8_ptq.onnx"),

    "st_stdcv1_pt_cocostuff_3x352x352_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_3x352x352_w4w8a8_ptq.onnx"),
    "st_stdcv1_pt_cocostuff_3x320x320_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_3x320x320_w4w8a8_ptq.onnx"),
    "st_stdcv1_pt_cocostuff_3x256x256_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_3x256x256_w4w8a8_ptq.onnx"),

    "bisenetv2_pt_cocostuff_3x352x352_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_3x352x352_w4w8a8_ptq.onnx"),
    "bisenetv2_pt_cocostuff_3x320x320_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_3x320x320_w4w8a8_ptq.onnx"),
    "bisenetv2_pt_cocostuff_3x256x256_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_3x256x256_w4w8a8_ptq.onnx"),

    ############# cocostuff-person W4W8A8 PTQ #############
    "stdcv1_pt_cocostuff_person_3x352x352_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_person_3x352x352_w4w8a8_ptq.onnx"),
    "stdcv1_pt_cocostuff_person_3x320x320_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_person_3x320x320_w4w8a8_ptq.onnx"),
    "stdcv1_pt_cocostuff_person_3x256x256_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "stdcv1_pt_cocostuff_person_3x256x256_w4w8a8_ptq.onnx"),

    "st_stdcv1_pt_cocostuff_person_3x352x352_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_person_3x352x352_w4w8a8_ptq.onnx"),
    "st_stdcv1_pt_cocostuff_person_3x320x320_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_person_3x320x320_w4w8a8_ptq.onnx"),
    "st_stdcv1_pt_cocostuff_person_3x256x256_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_stdcv1_pt_cocostuff_person_3x256x256_w4w8a8_ptq.onnx"),

    "bisenetv2_pt_cocostuff_person_3x352x352_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_person_3x352x352_w4w8a8_ptq.onnx"),
    "bisenetv2_pt_cocostuff_person_3x320x320_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_person_3x320x320_w4w8a8_ptq.onnx"),
    "bisenetv2_pt_cocostuff_person_3x256x256_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "bisenetv2_pt_cocostuff_person_3x256x256_w4w8a8_ptq.onnx"),
}