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


CHECKPOINT_STORAGE_URL_REID=os.path.join(CHECKPOINTS_USED_STORAGE, "re_identification/checkpoints/")
PRETRAINED_MODEL_URLS = {
    # mobilenetv2
    "mobilenetv2_a035_deepsportradar_256x128x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_REID, "mobilenetv2_a035_deepsportradar_256x128x3_float32.keras"),
    "mobilenetv2_a035_deepsportradar_256x128x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_REID, "mobilenetv2_a035_deepsportradar_256x128x3_w8a8_ptq.tflite"),
    "mobilenetv2_a100_deepsportradar_256x128x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_REID, "mobilenetv2_a100_deepsportradar_256x128x3_float32.keras"),
    "mobilenetv2_a100_deepsportradar_256x128x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_REID, "mobilenetv2_a100_deepsportradar_256x128x3_w8a8_ptq.tflite"),

    # osnet
    "osnet_a025_deepsportradar_256x128x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_REID, "osnet_a025_deepsportradar_256x128x3_float32.keras"),
    "osnet_a025_deepsportradar_256x128x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_REID, "osnet_a025_deepsportradar_256x128x3_w8a8_ptq.tflite"),
    "osnet_a100_deepsportradar_256x128x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_REID, "osnet_a100_deepsportradar_256x128x3_float32.keras"),
    "osnet_a100_deepsportradar_256x128x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_REID, "osnet_a100_deepsportradar_256x128x3_w8a8_ptq.tflite"),

}