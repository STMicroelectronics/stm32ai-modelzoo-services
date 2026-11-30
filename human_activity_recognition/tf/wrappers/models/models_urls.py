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


CHECKPOINT_STORAGE_URL_HAR=os.path.join(CHECKPOINTS_USED_STORAGE, "human_activity_recognition/checkpoints/")

PRETRAINED_MODEL_URLS = {
    # st_gmp keras models
    "st_gmp_mobility_v1_24x3x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_HAR, "st_gmp_mobility_v1_24x3x1_float32.keras"),
    "st_gmp_mobility_v1_48x3x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_HAR, "st_gmp_mobility_v1_48x3x1_float32.keras"),
    "st_gmp_wisdm_24x3x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_HAR, "st_gmp_wisdm_24x3x1_float32.keras"),
    "st_gmp_wisdm_48x3x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_HAR, "st_gmp_wisdm_48x3x1_float32.keras"),    

    # st_ign keras models
    "st_ign_mobility_v1_24x3x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_HAR, "st_ign_mobility_v1_24x3x1_float32.keras"),
    "st_ign_mobility_v1_48x3x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_HAR, "st_ign_mobility_v1_48x3x1_float32.keras"),
    "st_ign_wisdm_24x3x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_HAR, "st_ign_wisdm_24x3x1_float32.keras"),
    "st_ign_wisdm_48x3x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_HAR, "st_ign_wisdm_48x3x1_float32.keras"), 

}
