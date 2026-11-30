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


CHECKPOINT_STORAGE_URL_OD=os.path.join(CHECKPOINTS_USED_STORAGE, "object_detection/checkpoints/")
MODEL_CHECKPOINTS = {
    "st_resnettiny_actrelu_pt_imagenet_3x224x224_float32" : "st_resnettiny_actrelu_pt_imagenet_3x224x224_float32.pth.tar", 
    "st_resnetmilli_actrelu_pt_imagenet_3x224x224_float32" : "st_resnetmilli_actrelu_pt_imagenet_3x224x224_float32.pth.tar", 
    
    ## YOLOD v2 640px COCO # 
    "st_yolodv2tiny_actrelu_pt_coco_3x640x640_float32" : "st_yolodv2tiny_actrelu_pt_coco_3x640x640_float32.pth", 
    "st_yolodv2milli_actrelu_pt_coco_3x640x640_float32" : "st_yolodv2milli_actrelu_pt_coco_3x640x640_float32.pth",
    
    ## YOLOD v2 Tiny 320px 288px # 
    "st_yolodv2tiny_actrelu_pt_coco_3x288x288_float32" : "st_yolodv2tiny_actrelu_pt_coco_3x288x288_float32.pth",
    ## YOLOD v2 320px COCO # 
    "st_yolodv2milli_actrelu_pt_coco_3x320x320_float32" : "st_yolodv2milli_actrelu_pt_coco_3x320x320_float32.pth",
    
    ## YOLOD v2 192px COCO # 
    "st_yolodv2milli_actrelu_pt_coco_3x192x192_float32" : "st_yolodv2milli_actrelu_pt_coco_3x192x192_float32.pth",
    "st_yolodv2tiny_actrelu_pt_coco_3x192x192_float32" : "st_yolodv2tiny_actrelu_pt_coco_3x192x192_float32.pth",
        
    # YOLODv2Tiny coco_person 
    "st_yolodv2tiny_actrelu_pt_coco_person_3x192x192_float32" : "st_yolodv2tiny_actrelu_pt_coco_person_3x192x192_float32.pth", 
    "st_yolodv2tiny_actrelu_pt_coco_person_3x256x256_float32" : "st_yolodv2tiny_actrelu_pt_coco_person_3x256x256_float32.pth",
    "st_yolodv2tiny_actrelu_pt_coco_person_3x288x288_float32" : "st_yolodv2tiny_actrelu_pt_coco_person_3x288x288_float32.pth",
    
    # YOLODv2Milli coco_person
    "st_yolodv2milli_actrelu_pt_coco_person_3x192x192_float32" : "st_yolodv2milli_actrelu_pt_coco_person_3x192x192_float32.pth", 
    "st_yolodv2milli_actrelu_pt_coco_person_3x256x256_float32" : "st_yolodv2milli_actrelu_pt_coco_person_3x256x256_float32.pth",
     "st_yolodv2milli_actrelu_pt_coco_person_3x320x320_float32" : "st_yolodv2milli_actrelu_pt_coco_person_3x320x320_float32.pth", 
    
    # SSD 300px Pascal VOC 
    "ssd_mobilenetv1_pt_voc_3x300x300_float32" : "ssd_mobilenetv1_pt_voc_3x300x300_float32.pth",
    "ssdlite_mobilenetv1_pt_voc_3x300x300_float32" : "ssdlite_mobilenetv1_pt_voc_3x300x300_float32.pth", 
    "ssd_mobilenetv2_pt_voc_3x300x300_float32" : "ssd_mobilenetv2_pt_voc_3x300x300_float32.pth",
    "ssdlite_mobilenetv2_pt_voc_3x300x300_float32" : "ssdlite_mobilenetv2_pt_voc_3x300x300_float32.pth",
    "ssdlite_mobilenetv3small_pt_voc_3x300x300_float32" : "ssdlite_mobilenetv3small_pt_voc_3x300x300_float32.pth",
    "ssdlite_mobilenetv3large_pt_voc_3x300x300_float32" : "ssdlite_mobilenetv3large_pt_voc_3x300x300_float32.pth", 
    
    # SSD backbone pretrained Imagenet 224px  
    "mobilenetv1_basenet_imagenet_3x224x224_float32" :  "mobilenetv1_basenet_imagenet_3x224x224_float32.pth",
    "mobilenetv2_basenet_imagenet_3x224x224_float32" :  "mobilenetv2_basenet_imagenet_3x224x224_float32.pth",
    
    # SSD 300px coco person 
    "ssd_mobilenetv1_pt_coco_person_3x300x300_float32" : "ssd_mobilenetv1_pt_coco_person_3x300x300_float32.pth",
    "ssd_mobilenetv2_pt_coco_person_3x300x300_float32" : "ssd_mobilenetv2_pt_coco_person_3x300x300_float32.pth", 
    "ssdlite_mobilenetv1_pt_coco_person_3x300x300_float32" : "ssdlite_mobilenetv1_pt_coco_person_3x300x300_float32.pth", 
    "ssdlite_mobilenetv2_pt_coco_person_3x300x300_float32" : "ssdlite_mobilenetv2_pt_coco_person_3x300x300_float32.pth",
    "ssdlite_mobilenetv3small_pt_coco_person_3x300x300_float32" : "ssdlite_mobilenetv3small_pt_coco_person_3x300x300_float32.pth",
    "ssdlite_mobilenetv3large_pt_coco_person_3x300x300_float32" : "ssdlite_mobilenetv3large_pt_coco_person_3x300x300_float32.pth",

    # SSD 300px coco (80-classes) 
    "ssd_mobilenetv1_pt_coco_3x300x300_float32" : "ssd_mobilenetv1_pt_coco_3x300x300_float32.pth",
    "ssd_mobilenetv2_pt_coco_3x300x300_float32" : "ssd_mobilenetv2_pt_coco_3x300x300_float32.pth", 
    "ssdlite_mobilenetv1_pt_coco_3x300x300_float32" : "ssdlite_mobilenetv1_pt_coco_3x300x300_float32.pth", 
    "ssdlite_mobilenetv2_pt_coco_3x300x300_float32" : "ssdlite_mobilenetv2_pt_coco_3x300x300_float32.pth",
    "ssdlite_mobilenetv3small_pt_coco_3x300x300_float32" : "ssdlite_mobilenetv3small_pt_coco_3x300x300_float32.pth",
    "ssdlite_mobilenetv3large_pt_coco_3x300x300_float32" : "ssdlite_mobilenetv3large_pt_coco_3x300x300_float32.pth",
    
}