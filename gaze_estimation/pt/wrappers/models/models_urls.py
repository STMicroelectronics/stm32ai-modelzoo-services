# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os

from common.utils import CHECKPOINTS_USED_STORAGE


CHECKPOINT_STORAGE_URL_GE = os.path.join(CHECKPOINTS_USED_STORAGE, "gaze_estimation/checkpoints/")

PRETRAINED_MODEL_URLS = {
    "st_resnettiny_actrelu_pt_ethxgaze_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_GE, "st_resnettiny_actrelu_pt_ethxgaze_3x224x224_float32.onnx"),
    "st_resnettiny_actrelu_pt_ethxgaze_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_GE, "st_resnettiny_actrelu_pt_ethxgaze_3x224x224_w8a8_ptq.onnx"),
    "st_resnetmicro_actrelu_pt_ethxgaze_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_GE, "st_resnetmicro_actrelu_pt_ethxgaze_3x224x224_float32.onnx"),
    "st_resnetmicro_actrelu_pt_ethxgaze_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_GE, "st_resnetmicro_actrelu_pt_ethxgaze_3x224x224_w8a8_ptq.onnx"),
    "st_resnetnano_actrelu_pt_ethxgaze_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_GE, "st_resnetnano_actrelu_pt_ethxgaze_3x224x224_float32.onnx"),
    "st_resnetnano_actrelu_pt_ethxgaze_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_GE, "st_resnetnano_actrelu_pt_ethxgaze_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv2_w035_pt_ethxgaze_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_GE, "mobilenetv2_w035_pt_ethxgaze_3x224x224_float32.onnx"),
    "mobilenetv2_w035_pt_ethxgaze_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_GE, "mobilenetv2_w035_pt_ethxgaze_3x224x224_w8a8_ptq.onnx"),
}