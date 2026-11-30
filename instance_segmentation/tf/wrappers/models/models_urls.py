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


CHECKPOINT_STORAGE_URL_INSTSEG=os.path.join(CHECKPOINTS_USED_STORAGE, "instance_segmentation/checkpoints/")
PRETRAINED_MODEL_URLS = {
    # yolov8n
    "yolov8n_coco_is_256x256x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_INSTSEG, "yolov8n_coco_is_256x256x3_w8a8_ptq.tflite"),
    "yolov8n_coco_is_320x320x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_INSTSEG, "yolov8n_coco_is_320x320x3_w8a8_ptq.tflite"),

    # yolov11n
    "yolov11n_coco_is_256x256x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_INSTSEG, "yolov11n_coco_is_256x256x3_w8a8_ptq.tflite"),

}
