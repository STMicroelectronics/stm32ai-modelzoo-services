# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/
import os
from common.utils import CHECKPOINTS_USED_STORAGE

CHECKPOINT_STORAGE_URL_SEMSEG=os.path.join(CHECKPOINTS_USED_STORAGE, "semantic_segmentation/checkpoints/")

MODEL_CHECKPOINTS = {
    # STDC and bisenet backbone 
    "stdcv1_backbone": "STDCNet813M_73.91.tar",
    "bisenetv2_backbone": "bisenetv2_backbone.pth",
    
    ############# cocostuff pretrained weights #############
    "stdcv1_pt_cocostuff_3x640x640_float32": "stdcv1_pt_cocostuff_3x640x640_float32.pth",
    "stdcv1_pt_cocostuff_3x352x352_float32": "stdcv1_pt_cocostuff_3x352x352_float32.pth",
    "stdcv1_pt_cocostuff_3x320x320_float32": "stdcv1_pt_cocostuff_3x320x320_float32.pth",
    "stdcv1_pt_cocostuff_3x256x256_float32": "stdcv1_pt_cocostuff_3x256x256_float32.pth",

    "st_stdcv1_pt_cocostuff_3x640x640_float32": "st_stdcv1_pt_cocostuff_3x640x640_float32.pth",
    "st_stdcv1_pt_cocostuff_3x352x352_float32": "st_stdcv1_pt_cocostuff_3x352x352_float32.pth",
    "st_stdcv1_pt_cocostuff_3x320x320_float32": "st_stdcv1_pt_cocostuff_3x320x320_float32.pth",
    "st_stdcv1_pt_cocostuff_3x256x256_float32": "st_stdcv1_pt_cocostuff_3x256x256_float32.pth",
    
    "bisenetv2_pt_cocostuff_3x640x640_float32": "bisenetv2_pt_cocostuff_3x640x640_float32.pth",
    "bisenetv2_pt_cocostuff_3x352x352_float32": "bisenetv2_pt_cocostuff_3x352x352_float32.pth",
    "bisenetv2_pt_cocostuff_3x320x320_float32": "bisenetv2_pt_cocostuff_3x320x320_float32.pth",
    "bisenetv2_pt_cocostuff_3x256x256_float32": "bisenetv2_pt_cocostuff_3x256x256_float32.pth",
    
    ############# cocostuff-person pretrained weights #############
    "stdcv1_pt_cocostuff_person_3x640x640_float32": "stdcv1_pt_cocostuff_person_3x640x640_float32.pth",
    "stdcv1_pt_cocostuff_person_3x352x352_float32": "stdcv1_pt_cocostuff_person_3x352x352_float32.pth",
    "stdcv1_pt_cocostuff_person_3x320x320_float32": "stdcv1_pt_cocostuff_person_3x320x320_float32.pth",
    "stdcv1_pt_cocostuff_person_3x256x256_float32": "stdcv1_pt_cocostuff_person_3x256x256_float32.pth",

    "st_stdcv1_pt_cocostuff_person_3x640x640_float32": "st_stdcv1_pt_cocostuff_person_3x640x640_float32.pth",
    "st_stdcv1_pt_cocostuff_person_3x352x352_float32": "st_stdcv1_pt_cocostuff_person_3x352x352_float32.pth",
    "st_stdcv1_pt_cocostuff_person_3x320x320_float32": "st_stdcv1_pt_cocostuff_person_3x320x320_float32.pth",
    "st_stdcv1_pt_cocostuff_person_3x256x256_float32": "st_stdcv1_pt_cocostuff_person_3x256x256_float32.pth",
    
    "bisenetv2_pt_cocostuff_person_3x640x640_float32": "bisenetv2_pt_cocostuff_person_3x640x640_float32.pth",
    "bisenetv2_pt_cocostuff_person_3x352x352_float32": "bisenetv2_pt_cocostuff_person_3x352x352_float32.pth",
    "bisenetv2_pt_cocostuff_person_3x320x320_float32": "bisenetv2_pt_cocostuff_person_3x320x320_float32.pth",
    "bisenetv2_pt_cocostuff_person_3x256x256_float32": "bisenetv2_pt_cocostuff_person_3x256x256_float32.pth",
}
