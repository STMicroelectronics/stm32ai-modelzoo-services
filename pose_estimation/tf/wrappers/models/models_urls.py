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


CHECKPOINT_STORAGE_URL_PE=os.path.join(CHECKPOINTS_USED_STORAGE, "pose_estimation/checkpoints/")
PRETRAINED_MODEL_URLS = {
    # yolov8n
    "yolov8n_pose_coco_person_17kpts_192x192x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "yolov8n_pose_coco_person_17kpts_192x192x3_w8a8_ptq.tflite"),
    "yolov8n_pose_coco_person_17kpts_256x256x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "yolov8n_pose_coco_person_17kpts_256x256x3_w8a8_ptq.tflite"),
    "yolov8n_pose_coco_person_17kpts_320x320x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "yolov8n_pose_coco_person_17kpts_320x320x3_w8a8_ptq.tflite"),

    # yolov11n
    "yolov11n_pose_coco_person_17kpts_256x256x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "yolov11n_pose_coco_person_17kpts_256x256x3_w8a8_ptq.tflite"),
    "yolov11n_pose_coco_person_17kpts_320x320x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "yolov11n_pose_coco_person_17kpts_320x320x3_w8a8_ptq.tflite"),

    # yolo26n
    "yolo26n_pose_coco_person_17kpts_3x256x256_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "yolo26n_pose_coco_person_17kpts_3x256x256_w8a8_ptq.onnx"),

    # st_movenet_lightning_a100_heatmaps
    "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_192x192x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_192x192x3_float32.keras"),
    "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_192x192x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_192x192x3_w8a8_ptq.tflite"),
    "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_192x192x3_w8a8_ptq_pertensor": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_192x192x3_w8a8_ptq_pertensor.tflite"),
    "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_224x224x3_float32.keras"),
    "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_224x224x3_w8a8_ptq.tflite"),
    "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_224x224x3_w8a8_ptq_pertensor": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_224x224x3_w8a8_ptq_pertensor.tflite"),
    "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_256x256x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_256x256x3_float32.keras"),
    "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_256x256x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_256x256x3_w8a8_ptq.tflite"),
    "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_256x256x3_w8a8_ptq_pertensor": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_coco_person_17kpts_256x256x3_w8a8_ptq_pertensor.tflite"),

    "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_192x192x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_192x192x3_float32.keras"),
    "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_192x192x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_192x192x3_w8a8_ptq.tflite"),
    "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_192x192x3_w8a8_ptq_pertensor": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_192x192x3_w8a8_ptq_pertensor.tflite"),
    "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_224x224x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_224x224x3_float32.keras"),
    "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_224x224x3_w8a8_ptq.tflite"),
    "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_224x224x3_w8a8_ptq_pertensor": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_224x224x3_w8a8_ptq_pertensor.tflite"),
    "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_256x256x3_float32": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_256x256x3_float32.keras"),
    "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_256x256x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_256x256x3_w8a8_ptq.tflite"),
    "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_256x256x3_w8a8_ptq_pertensor": os.path.join(CHECKPOINT_STORAGE_URL_PE, "st_movenet_lightning_a100_heatmaps_custom_coco_person_17kpts_256x256x3_w8a8_ptq_pertensor.tflite"),

    # movenet_singlepose
    "movenet_singlepose_lightning_a100_custom_dataset_person_17kpts_192x192x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "movenet_singlepose_lightning_a100_custom_dataset_person_17kpts_192x192x3_w8a8_ptq.tflite"),
    "movenet_singlepose_thunder_a100_custom_dataset_person_17kpts_256x256x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "movenet_singlepose_thunder_a100_custom_dataset_person_17kpts_256x256x3_w8a8_ptq.tflite"),

    # facelandmarksv1
    "facelandmarksv1_custom_dataset_head_468kpts_3x192x192_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "facelandmarksv1_custom_dataset_head_468kpts_3x192x192_w8a8_ptq.onnx"),

    # handlandmarks_full
    "handlandmarks_full_custom_dataset_hands_21kpts_224x224x3_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_PE, "handlandmarks_full_custom_dataset_hands_21kpts_224x224x3_w8a8_ptq.tflite"),

}
