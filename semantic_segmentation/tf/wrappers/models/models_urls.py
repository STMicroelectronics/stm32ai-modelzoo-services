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
    "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_256x256x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_256x256x3_float32.keras"),
    "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_320x320x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_320x320x3_float32.keras"),
    "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_416x416x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_416x416x3_float32.keras"),
    "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x256x256_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x256x256_w8a8_ptq.onnx"),
    "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x320x320_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x320x320_w8a8_ptq.onnx"),
    "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x416x416_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x416x416_w8a8_ptq.onnx"),
    "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x256x256_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x256x256_w4w8a8_ptq.onnx"),
    "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x320x320_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x320x320_w4w8a8_ptq.onnx"),
    "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x416x416_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SEMSEG, "st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x416x416_w4w8a8_ptq.onnx"),
}
