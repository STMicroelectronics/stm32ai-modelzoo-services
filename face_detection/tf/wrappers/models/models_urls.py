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


CHECKPOINT_STORAGE_URL_FD=os.path.join(CHECKPOINTS_USED_STORAGE, "face_detection/checkpoints/")
PRETRAINED_MODEL_URLS = {
    # blazeface_front
    "blazeface_front_widerface_3x128x128_float32": os.path.join(CHECKPOINT_STORAGE_URL_FD, "blazeface_front_widerface_3x128x128_float32.onnx"),
    "blazeface_front_widerface_128x128x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_FD, "blazeface_front_widerface_128x128x3_w8a8_ptq.tflite"),

    # yunetn
    "yunetn_widerface_3x320x320_float32": os.path.join(CHECKPOINT_STORAGE_URL_FD, "yunetn_widerface_3x320x320_float32.onnx"),
    "yunetn_widerface_3x320x320_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_FD, "yunetn_widerface_3x320x320_w8a8_ptq.onnx"),

}
