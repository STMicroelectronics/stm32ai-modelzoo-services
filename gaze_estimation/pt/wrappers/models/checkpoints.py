# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
from common.utils import CHECKPOINTS_USED_STORAGE


CHECKPOINT_STORAGE_URL_GE = os.path.join(CHECKPOINTS_USED_STORAGE, "gaze_estimation/checkpoints/")

MODEL_CHECKPOINTS = {
    "st_resnettiny_actrelu_pt_imagenet_3x224x224_float32": "st_resnettiny_actrelu_pt_imagenet_3x224x224_float32.pth.tar",
    "st_resnettiny_actrelu_bn_pt_imagenet_3x224x224_float32": "st_resnettiny_actrelu_bn_pt_imagenet_3x224x224_float32.pth.tar",
    "st_resnetmicro_actrelu_pt_imagenet_3x224x224_float32": "st_resnetmicro_actrelu_pt_imagenet_3x224x224_float32.pth.tar",
    "st_resnetnano_actrelu_pt_imagenet_3x224x224_float32": "st_resnetnano_actrelu_pt_imagenet_3x224x224_float32.pth.tar",
    "mobilenetv2_w035_pt_imagenet_3x224x224_float32": "mobilenetv2_w035_pt_imagenet_3x224x224_float32.pt",
}