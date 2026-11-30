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


CHECKPOINT_STORAGE_URL_OD=os.path.join(CHECKPOINTS_USED_STORAGE, "object_detection/checkpoints/")
PRETRAINED_MODEL_URLS = {
    # st_yolodv2tiny
    "st_yolodv2tiny_actrelu_pt_coco_3x192x192_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_3x192x192_float32.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_3x192x192_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_3x192x192_w8a8_ptq.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_3x192x192_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_3x192x192_w4w8a8_ptq.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_3x288x288_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_3x288x288_float32.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_3x288x288_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_3x288x288_w8a8_ptq.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_3x288x288_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_3x288x288_w4w8a8_ptq.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_3x640x640_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_3x640x640_float32.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_3x640x640_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_3x640x640_w8a8_ptq.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_3x640x640_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_3x640x640_w4w8a8_ptq.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_person_3x192x192_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_person_3x192x192_float32.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_person_3x192x192_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_person_3x192x192_w8a8_ptq.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_person_3x192x192_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_person_3x192x192_w4w8a8_ptq.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_person_3x256x256_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_person_3x256x256_float32.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_person_3x256x256_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_person_3x256x256_w8a8_ptq.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_person_3x256x256_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_person_3x256x256_w4w8a8_ptq.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_person_3x288x288_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_person_3x288x288_float32.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_person_3x288x288_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_person_3x288x288_w8a8_ptq.onnx"),
    "st_yolodv2tiny_actrelu_pt_coco_person_3x288x288_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2tiny_actrelu_pt_coco_person_3x288x288_w4w8a8_ptq.onnx"),

    # st_yolodv2milli
    "st_yolodv2milli_actrelu_pt_coco_3x192x192_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_3x192x192_float32.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_3x192x192_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_3x192x192_w8a8_ptq.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_3x192x192_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_3x192x192_w4w8a8_ptq.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_3x320x320_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_3x320x320_float32.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_3x320x320_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_3x320x320_w8a8_ptq.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_3x320x320_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_3x320x320_w4w8a8_ptq.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_3x640x640_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_3x640x640_float32.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_3x640x640_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_3x640x640_w8a8_ptq.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_3x640x640_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_3x640x640_w4w8a8_ptq.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_person_3x192x192_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_person_3x192x192_float32.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_person_3x192x192_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_person_3x192x192_w8a8_ptq.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_person_3x192x192_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_person_3x192x192_w4w8a8_ptq.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_person_3x256x256_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_person_3x256x256_float32.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_person_3x256x256_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_person_3x256x256_w8a8_ptq.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_person_3x256x256_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_person_3x256x256_w4w8a8_ptq.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_person_3x320x320_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_person_3x320x320_float32.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_person_3x320x320_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_person_3x320x320_w8a8_ptq.onnx"),
    "st_yolodv2milli_actrelu_pt_coco_person_3x320x320_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "st_yolodv2milli_actrelu_pt_coco_person_3x320x320_w4w8a8_ptq.onnx"),

    # ssd_mobilenetv1
    "ssd_mobilenetv1_pt_coco_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssd_mobilenetv1_pt_coco_3x300x300_float32.onnx"),
    "ssd_mobilenetv1_pt_coco_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssd_mobilenetv1_pt_coco_3x300x300_w8a8_ptq.onnx"),
    "ssd_mobilenetv1_pt_coco_person_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssd_mobilenetv1_pt_coco_person_3x300x300_float32.onnx"),
    "ssd_mobilenetv1_pt_coco_person_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssd_mobilenetv1_pt_coco_person_3x300x300_w8a8_ptq.onnx"),
    "ssd_mobilenetv1_pt_voc_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssd_mobilenetv1_pt_voc_3x300x300_float32.onnx"),
    "ssd_mobilenetv1_pt_voc_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssd_mobilenetv1_pt_voc_3x300x300_w8a8_ptq.onnx"),

    # ssd_mobilenetv2
    "ssd_mobilenetv2_pt_coco_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssd_mobilenetv2_pt_coco_3x300x300_float32.onnx"),
    "ssd_mobilenetv2_pt_coco_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssd_mobilenetv2_pt_coco_3x300x300_w8a8_ptq.onnx"),
    "ssd_mobilenetv2_pt_coco_person_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssd_mobilenetv2_pt_coco_person_3x300x300_float32.onnx"),
    "ssd_mobilenetv2_pt_coco_person_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssd_mobilenetv2_pt_coco_person_3x300x300_w8a8_ptq.onnx"),
    "ssd_mobilenetv2_pt_voc_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssd_mobilenetv2_pt_voc_3x300x300_float32.onnx"),
    "ssd_mobilenetv2_pt_voc_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssd_mobilenetv2_pt_voc_3x300x300_w8a8_ptq.onnx"),

    # ssdlite_mobilenetv1
    "ssdlite_mobilenetv1_pt_coco_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv1_pt_coco_3x300x300_float32.onnx"),
    "ssdlite_mobilenetv1_pt_coco_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv1_pt_coco_3x300x300_w8a8_ptq.onnx"),
    "ssdlite_mobilenetv1_pt_coco_person_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv1_pt_coco_person_3x300x300_float32.onnx"),
    "ssdlite_mobilenetv1_pt_coco_person_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv1_pt_coco_person_3x300x300_w8a8_ptq.onnx"),
    "ssdlite_mobilenetv1_pt_voc_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv1_pt_voc_3x300x300_float32.onnx"),
    "ssdlite_mobilenetv1_pt_voc_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv1_pt_voc_3x300x300_w8a8_ptq.onnx"),

    # ssdlite_mobilenetv2
    "ssdlite_mobilenetv2_pt_coco_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv2_pt_coco_3x300x300_float32.onnx"),
    "ssdlite_mobilenetv2_pt_coco_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv2_pt_coco_3x300x300_w8a8_ptq.onnx"),
    "ssdlite_mobilenetv2_pt_coco_person_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv2_pt_coco_person_3x300x300_float32.onnx"),
    "ssdlite_mobilenetv2_pt_coco_person_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv2_pt_coco_person_3x300x300_w8a8_ptq.onnx"),
    "ssdlite_mobilenetv2_pt_voc_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv2_pt_voc_3x300x300_float32.onnx"),
    "ssdlite_mobilenetv2_pt_voc_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv2_pt_voc_3x300x300_w8a8_ptq.onnx"),

    # ssdlite_mobilenetv3small
    "ssdlite_mobilenetv3small_pt_coco_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv3small_pt_coco_3x300x300_float32.onnx"),
    "ssdlite_mobilenetv3small_pt_coco_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv3small_pt_coco_3x300x300_w8a8_ptq.onnx"),
    "ssdlite_mobilenetv3small_pt_coco_person_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv3small_pt_coco_person_3x300x300_float32.onnx"),
    "ssdlite_mobilenetv3small_pt_coco_person_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv3small_pt_coco_person_3x300x300_w8a8_ptq.onnx"),
    "ssdlite_mobilenetv3small_pt_voc_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv3small_pt_voc_3x300x300_float32.onnx"),
    "ssdlite_mobilenetv3small_pt_voc_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv3small_pt_voc_3x300x300_w8a8_ptq.onnx"),

    # ssdlite_mobilenetv3large
    "ssdlite_mobilenetv3large_pt_coco_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv3large_pt_coco_3x300x300_float32.onnx"),
    "ssdlite_mobilenetv3large_pt_coco_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv3large_pt_coco_3x300x300_w8a8_ptq.onnx"),
    "ssdlite_mobilenetv3large_pt_coco_person_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv3large_pt_coco_person_3x300x300_float32.onnx"),
    "ssdlite_mobilenetv3large_pt_coco_person_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv3large_pt_coco_person_3x300x300_w8a8_ptq.onnx"),
    "ssdlite_mobilenetv3large_pt_voc_3x300x300_float32": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv3large_pt_voc_3x300x300_float32.onnx"),
    "ssdlite_mobilenetv3large_pt_voc_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_OD, "ssdlite_mobilenetv3large_pt_voc_3x300x300_w8a8_ptq.onnx"),
    
}