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


CHECKPOINT_STORAGE_URL_HPR=os.path.join(CHECKPOINTS_USED_STORAGE, "hand_posture/checkpoints/")

PRETRAINED_MODEL_URLS = {
    # st_cnn2d_handposture keras models
    "st_cnn2d_handposture_st_vl53l5cx_8classes_8x8x2_float32": os.path.join(CHECKPOINT_STORAGE_URL_HPR, "st_cnn2d_handposture_st_vl53l5cx_8classes_8x8x2_float32.keras"),
    "st_cnn2d_handposture_st_vl53l8cx_8classes_8x8x2_float32": os.path.join(CHECKPOINT_STORAGE_URL_HPR, "st_cnn2d_handposture_st_vl53l8cx_8classes_8x8x2_float32.keras"),

}
