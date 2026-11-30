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


CHECKPOINT_STORAGE_URL_AED=os.path.join(CHECKPOINTS_USED_STORAGE, "audio_event_detection/checkpoints/")
PRETRAINED_MODEL_URLS = {
    # miniresnetv1
    "miniresnetv1_s1_esc10_64x50x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_AED, "miniresnetv1_s1_esc10_64x50x1_float32.keras"),
    "miniresnetv1_s1_esc10_64x50x1_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_AED, "miniresnetv1_s1_esc10_64x50x1_w8a8_ptq.tflite"),
    "miniresnetv1_s2_esc10_64x50x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_AED, "miniresnetv1_s2_esc10_64x50x1_float32.keras"),
    "miniresnetv1_s2_esc10_64x50x1_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_AED, "miniresnetv1_s2_esc10_64x50x1_w8a8_ptq.tflite"),

    # miniresnetv2
    "miniresnetv2_s1_esc10_64x50x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_AED, "miniresnetv2_s1_esc10_64x50x1_float32.keras"),
    "miniresnetv2_s1_esc10_64x50x1_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_AED, "miniresnetv2_s1_esc10_64x50x1_w8a8_ptq.tflite"),
    "miniresnetv2_s2_esc10_64x50x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_AED, "miniresnetv2_s2_esc10_64x50x1_float32.keras"),
    "miniresnetv2_s2_esc10_64x50x1_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_AED, "miniresnetv2_s2_esc10_64x50x1_w8a8_ptq.tflite"),

    # yamnet
    "yamnet_e256_esc10_64x96x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_AED, "yamnet_e256_esc10_64x96x1_float32.keras"),
    "yamnet_e256_esc10_64x96x1_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_AED, "yamnet_e256_esc10_64x96x1_w8a8_ptq.tflite"),
    "yamnet_e256_fsd50k_64x96x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_AED, "yamnet_e256_fsd50k_64x96x1_float32.keras"),
    "yamnet_e256_fsd50k_64x96x1_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_AED, "yamnet_e256_fsd50k_64x96x1_w8a8_ptq.tflite"),
    "yamnet_e256_unknownclass_fsd50k_64x96x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_AED, "yamnet_e256_unknownclass_fsd50k_64x96x1_float32.keras"),
    "yamnet_e256_unknownclass_fsd50k_64x96x1_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_AED, "yamnet_e256_unknownclass_fsd50k_64x96x1_w8a8_ptq.tflite"),
    "yamnet_e1024_esc10_64x96x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_AED, "yamnet_e1024_esc10_64x96x1_float32.keras"),
    "yamnet_e1024_esc10_1x64x96_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_AED, "yamnet_e1024_esc10_1x64x96_w8a8_ptq.onnx"),
}