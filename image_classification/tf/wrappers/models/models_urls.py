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


CHECKPOINT_STORAGE_URL_IC=os.path.join(CHECKPOINTS_USED_STORAGE, "image_classification/checkpoints/")
PRETRAINED_MODEL_URLS = {
    # st_efficientnetlcv1
    "st_efficientnetlcv1_food101_128x128x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_efficientnetlcv1_food101_128x128x3_float32.keras"),
    "st_efficientnetlcv1_food101_3x128x128_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_efficientnetlcv1_food101_3x128x128_w8a8_ptq.onnx"),
    "st_efficientnetlcv1_food101_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_efficientnetlcv1_food101_224x224x3_float32.keras"),
    "st_efficientnetlcv1_food101_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_efficientnetlcv1_food101_3x224x224_w8a8_ptq.onnx"),
    "st_efficientnetlcv1_food101_3x224x224_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_efficientnetlcv1_food101_3x224x224_w4w8a8_ptq.onnx"),

    # efficientnetv2
    "efficientnetv2b0_food101_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b0_food101_224x224x3_float32.keras"),
    "efficientnetv2b0_food101_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b0_food101_224x224x3_w8a8_ptq.tflite"),
    "efficientnetv2b0_food101_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b0_food101_3x224x224_w8a8_ptq.onnx"),
    "efficientnetv2b0_food101_3x224x224_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b0_food101_3x224x224_w4w8a8_ptq.onnx"),
    "efficientnetv2b1_food101_240x240x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b1_food101_240x240x3_float32.keras"),
    "efficientnetv2b1_food101_240x240x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b1_food101_240x240x3_w8a8_ptq.tflite"),   
    "efficientnetv2b1_food101_3x240x240_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b1_food101_3x240x240_w8a8_ptq.onnx"),
    "efficientnetv2b1_food101_3x240x240_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b1_food101_3x240x240_w4w8a8_ptq.onnx"),
    "efficientnetv2b2_food101_260x260x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b2_food101_260x260x3_float32.keras"),
    "efficientnetv2b2_food101_260x260x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b2_food101_260x260x3_w8a8_ptq.tflite"),   
    "efficientnetv2b2_food101_3x260x260_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b2_food101_3x260x260_w8a8_ptq.onnx"),
    "efficientnetv2b2_food101_3x260x260_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b2_food101_3x260x260_w4w8a8_ptq.onnx"),
    "efficientnetv2s_food101_384x384x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2s_food101_384x384x3_float32.keras"),
    "efficientnetv2s_food101_384x384x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2s_food101_384x384x3_w8a8_ptq.tflite"),
    "efficientnetv2s_food101_3x384x384_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2s_food101_3x384x384_w8a8_ptq.onnx"),
    "efficientnetv2s_food101_3x384x384_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2s_food101_3x384x384_w4w8a8_ptq.onnx"),

    "efficientnetv2b0_imagenet_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b0_imagenet_224x224x3_float32.keras"),
    "efficientnetv2b0_imagenet_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b0_imagenet_224x224x3_w8a8_ptq.tflite"),   
    "efficientnetv2b0_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b0_imagenet_3x224x224_w8a8_ptq.onnx"),
    "efficientnetv2b0_imagenet_3x224x224_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b0_imagenet_3x224x224_w4w8a8_ptq.onnx"),
    "efficientnetv2b1_imagenet_240x240x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b1_imagenet_240x240x3_float32.keras"),
    "efficientnetv2b1_imagenet_240x240x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b1_imagenet_240x240x3_w8a8_ptq.tflite"),   
    "efficientnetv2b1_imagenet_3x240x240_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b1_imagenet_3x240x240_w8a8_ptq.onnx"),
    "efficientnetv2b1_imagenet_3x240x240_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b1_imagenet_3x240x240_w4w8a8_ptq.onnx"),
    "efficientnetv2b2_imagenet_260x260x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b2_imagenet_260x260x3_float32.keras"),
    "efficientnetv2b2_imagenet_260x260x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b2_imagenet_260x260x3_w8a8_ptq.tflite"),   
    "efficientnetv2b2_imagenet_3x260x260_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b2_imagenet_3x260x260_w8a8_ptq.onnx"),
    "efficientnetv2b2_imagenet_3x260x260_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b2_imagenet_3x260x260_w4w8a8_ptq.onnx"),
    "efficientnetv2b3_imagenet_300x300x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b3_imagenet_300x300x3_float32.keras"),
    "efficientnetv2b3_imagenet_300x300x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b3_imagenet_300x300x3_w8a8_ptq.tflite"),
    "efficientnetv2b3_imagenet_3x300x300_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b3_imagenet_3x300x300_w8a8_ptq.onnx"),
    "efficientnetv2b3_imagenet_3x300x300_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2b3_imagenet_3x300x300_w4w8a8_ptq.onnx"),
    "efficientnetv2s_imagenet_384x384x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2s_imagenet_384x384x3_float32.keras"),
    "efficientnetv2s_imagenet_384x384x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2s_imagenet_384x384x3_w8a8_ptq.tflite"),
    "efficientnetv2s_imagenet_3x384x384_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2s_imagenet_3x384x384_w8a8_ptq.onnx"),
    "efficientnetv2s_imagenet_3x384x384_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "efficientnetv2s_imagenet_3x384x384_w4w8a8_ptq.onnx"),

    # mobilenetv1
    "mobilenetv1_a100_food101_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv1_a100_food101_224x224x3_float32.keras"),
    "mobilenetv1_a100_food101_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv1_a100_food101_224x224x3_w8a8_ptq.tflite"),
    "mobilenetv1_a050_food101_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv1_a050_food101_224x224x3_float32.keras"),
    "mobilenetv1_a050_food101_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv1_a050_food101_224x224x3_w8a8_ptq.tflite"),
    "mobilenetv1_a025_food101_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv1_a025_food101_224x224x3_float32.keras"),
    "mobilenetv1_a025_food101_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv1_a025_food101_224x224x3_w8a8_ptq.tflite"),

    "mobilenetv1_a100_imagenet_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv1_a100_imagenet_224x224x3_float32.keras"),
    "mobilenetv1_a100_imagenet_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv1_a100_imagenet_224x224x3_w8a8_ptq.tflite"),
    "mobilenetv1_a050_imagenet_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv1_a050_imagenet_224x224x3_float32.keras"),
    "mobilenetv1_a050_imagenet_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv1_a050_imagenet_224x224x3_w8a8_ptq.tflite"),
    "mobilenetv1_a050_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv1_a050_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv1_a050_imagenet_3x224x224_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv1_a050_imagenet_3x224x224_w4w8a8_ptq.onnx"),
    "mobilenetv1_a025_imagenet_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv1_a025_imagenet_224x224x3_float32.keras"),
    "mobilenetv1_a025_imagenet_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv1_a025_imagenet_224x224x3_w8a8_ptq.tflite"),

    # mobilenetv2
    "mobilenetv2_a100_food101_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a100_food101_224x224x3_float32.keras"),
    "mobilenetv2_a100_food101_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a100_food101_224x224x3_w8a8_ptq.tflite"),
    "mobilenetv2_a100_food101_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a100_food101_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv2_a100_food101_3x224x224_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a100_food101_3x224x224_w4w8a8_ptq.onnx"),
    "mobilenetv2_a035_food101_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_food101_224x224x3_float32.keras"),
    "mobilenetv2_a035_food101_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_food101_224x224x3_w8a8_ptq.tflite"),
    "mobilenetv2_a035_food101_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_food101_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv2_a035_food101_3x224x224_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_food101_3x224x224_w4w8a8_ptq.onnx"),
    "mobilenetv2_a035_food101_128x128x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_food101_128x128x3_float32.keras"),
    "mobilenetv2_a035_food101_128x128x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_food101_128x128x3_w8a8_ptq.tflite"),
    "mobilenetv2_a035_food101_3x128x128_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_food101_3x128x128_w8a8_ptq.onnx"),
    "mobilenetv2_a035_food101_3x128x128_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_food101_3x128x128_w4w8a8_ptq.onnx"),

    "mobilenetv2_a035_imagenet_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_imagenet_224x224x3_float32.keras"),
    "mobilenetv2_a035_imagenet_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_imagenet_224x224x3_w8a8_ptq.tflite"),
    "mobilenetv2_a035_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv2_a035_imagenet_3x224x224_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_imagenet_3x224x224_w4w8a8_ptq.onnx"),
    "mobilenetv2_a035_imagenet_128x128x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_imagenet_128x128x3_float32.keras"),
    "mobilenetv2_a035_imagenet_128x128x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_imagenet_128x128x3_w8a8_ptq.tflite"),
    "mobilenetv2_a035_imagenet_3x128x128_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_imagenet_3x128x128_w8a8_ptq.onnx"),
    "mobilenetv2_a035_imagenet_3x128x128_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a035_imagenet_3x128x128_w4w8a8_ptq.onnx"),
    "mobilenetv2_a100_imagenet_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a100_imagenet_224x224x3_float32.keras"),
    "mobilenetv2_a100_imagenet_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a100_imagenet_224x224x3_w8a8_ptq.tflite"),
    "mobilenetv2_a100_imagenet_224x224x3_w8a8_ptq_pertensor": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a100_imagenet_224x224x3_w8a8_ptq_pertensor.tflite"),
    "mobilenetv2_a100_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a100_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv2_a100_imagenet_3x224x224_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a100_imagenet_3x224x224_w4w8a8_ptq.onnx"),
    "mobilenetv2_a140_imagenet_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a140_imagenet_224x224x3_float32.keras"),
    "mobilenetv2_a140_imagenet_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a140_imagenet_224x224x3_w8a8_ptq.tflite"),
    "mobilenetv2_a140_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a140_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv2_a140_imagenet_3x224x224_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a140_imagenet_3x224x224_w4w8a8_ptq.onnx"),

    # fdmobilenet
    "fdmobilenet_a025_food101_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "fdmobilenet_a025_food101_224x224x3_float32.keras"),
    "fdmobilenet_a025_food101_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "fdmobilenet_a025_food101_224x224x3_w8a8_ptq.tflite"),
    "fdmobilenet_a025_food101_128x128x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "fdmobilenet_a025_food101_128x128x3_float32.keras"),
    "fdmobilenet_a025_food101_128x128x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "fdmobilenet_a025_food101_128x128x3_w8a8_ptq.tflite"),

    # st_fdmobilenetv1
    "st_fdmobilenetv1_food101_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_fdmobilenetv1_food101_224x224x3_float32.keras"),
    "st_fdmobilenetv1_food101_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_fdmobilenetv1_food101_224x224x3_w8a8_ptq.tflite"),
    "st_fdmobilenetv1_food101_128x128x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_fdmobilenetv1_food101_128x128x3_float32.keras"),
    "st_fdmobilenetv1_food101_128x128x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_fdmobilenetv1_food101_128x128x3_w8a8_ptq.tflite"),

    # st_efficientnetlcv1
    "st_efficientnetlcv1_food101_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_efficientnetlcv1_food101_224x224x3_float32.keras"),
    "st_efficientnetlcv1_food101_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_efficientnetlcv1_food101_3x224x224_w8a8_ptq.onnx"),
    "st_efficientnetlcv1_food101_3x224x224_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_efficientnetlcv1_food101_3x224x224_w4w8a8_ptq.onnx"),
    "st_efficientnetlcv1_food101_128x128x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_efficientnetlcv1_food101_128x128x3_float32.keras"),
    "st_efficientnetlcv1_food101_3x128x128_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_efficientnetlcv1_food101_3x128x128_w8a8_ptq.onnx"),

    # squeezenetv11
    "squeezenetv11_food101_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "squeezenetv11_food101_224x224x3_float32.keras"),
    "squeezenetv11_food101_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "squeezenetv11_food101_224x224x3_w8a8_ptq.tflite"),
    "squeezenetv11_food101_128x128x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "squeezenetv11_food101_128x128x3_float32.keras"),
    "squeezenetv11_food101_128x128x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "squeezenetv11_food101_128x128x3_w8a8_ptq.tflite"),

    # resnet50v2
    "resnet50v2_food101_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "resnet50v2_food101_224x224x3_float32.keras"),
    "resnet50v2_food101_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "resnet50v2_food101_224x224x3_w8a8_ptq.tflite"),
    "resnet50v2_food101_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "resnet50v2_food101_3x224x224_w8a8_ptq.onnx"),
    "resnet50v2_food101_3x224x224_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "resnet50v2_food101_3x224x224_w4w8a8_ptq.onnx"),

    "resnet50v2_imagenet_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "resnet50v2_imagenet_224x224x3_float32.keras"),
    "resnet50v2_imagenet_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "resnet50v2_imagenet_224x224x3_w8a8_ptq.tflite"),
    "resnet50v2_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "resnet50v2_imagenet_3x224x224_w8a8_ptq.onnx"),
    "resnet50v2_imagenet_3x224x224_w4w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "resnet50v2_imagenet_3x224x224_w4w8a8_ptq.onnx"),
}