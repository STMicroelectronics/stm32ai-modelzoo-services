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


CHECKPOINT_STORAGE_URL_DE=os.path.join(CHECKPOINTS_USED_STORAGE, "depth_estimation/checkpoints/")

PRETRAINED_MODEL_URLS = {
    # fastdepth tflite models
    "fastdepth_nyu_depthv2_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_DE, "fastdepth_nyu_depthv2_224x224x3_w8a8_ptq.tflite"),
    "fastdepth_nyu_depthv2_256x256x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_DE, "fastdepth_nyu_depthv2_256x256x3_w8a8_ptq.tflite"),
    "fastdepth_nyu_depthv2_320x320x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_DE, "fastdepth_nyu_depthv2_320x320x3_w8a8_ptq.tflite"),
}
