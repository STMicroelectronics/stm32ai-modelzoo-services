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


CHECKPOINT_STORAGE_URL_SE=os.path.join(CHECKPOINTS_USED_STORAGE, "speech_enhancement/checkpoints/")
PRETRAINED_MODEL_URLS = {
    # stft_tcnn_medium_sigmoid
    "stft_tcnn_medium_sigmoid_valentini_1x257x40_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SE, "stft_tcnn_medium_sigmoid_valentini_1x257x40_w8a8_ptq.onnx"),
    "stft_tcnn_medium_sigmoid_valentini_1x257_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_SE, "stft_tcnn_medium_sigmoid_valentini_1x257_w8a8_ptq.onnx"),
    "stft_tcnn_medium_sigmoid_valentini_1x257_float32": os.path.join(CHECKPOINT_STORAGE_URL_SE, "stft_tcnn_medium_sigmoid_valentini_1x257_float32.onnx"),
}
