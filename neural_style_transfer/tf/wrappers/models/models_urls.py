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


CHECKPOINT_STORAGE_URL_NST=os.path.join(CHECKPOINTS_USED_STORAGE, "neural_style_transfer/checkpoints/")
PRETRAINED_MODEL_URLS = {
    # xinet_a75_noomp tflite only
    "xinet_a75_noomp_coco_picasso_muse_160x160x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_NST, "xinet_a75_noomp_coco_picasso_muse_160x160x3_w8a8_ptq.tflite"),
}
