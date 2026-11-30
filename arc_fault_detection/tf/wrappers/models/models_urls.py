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


CHECKPOINT_STORAGE_URL_AFD=os.path.join(CHECKPOINTS_USED_STORAGE, "arc_fault_detection/checkpoints/")
PRETRAINED_MODEL_URLS = {
    # st_conv
    "st_conv_freq_afd_test_bench_1x512x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_AFD, "st_conv_freq_afd_test_bench_1x512x1_float32.keras"),
    "st_conv_freq_afd_test_bench_1x512x1_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_AFD, "st_conv_freq_afd_test_bench_1x512x1_w8a8_ptq.tflite"),
    "st_conv_freq_afd_test_bench_4x512x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_AFD, "st_conv_freq_afd_test_bench_4x512x1_float32.keras"),
    "st_conv_freq_afd_test_bench_4x512x1_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_AFD, "st_conv_freq_afd_test_bench_4x512x1_w8a8_ptq.tflite"),
    "st_conv_time_afd_test_bench_1x512x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_AFD, "st_conv_time_afd_test_bench_1x512x1_float32.keras"),
    "st_conv_time_afd_test_bench_1x512x1_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_AFD, "st_conv_time_afd_test_bench_1x512x1_w8a8_ptq.tflite"),
    "st_conv_time_afd_test_bench_4x512x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_AFD, "st_conv_time_afd_test_bench_4x512x1_float32.keras"),
    "st_conv_time_afd_test_bench_4x512x1_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_AFD, "st_conv_time_afd_test_bench_4x512x1_w8a8_ptq.tflite"),

    # st_dense
    "st_dense_freq_afd_test_bench_1x512x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_AFD, "st_dense_freq_afd_test_bench_1x512x1_float32.keras"),
    "st_dense_freq_afd_test_bench_1x512x1_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_AFD, "st_dense_freq_afd_test_bench_1x512x1_w8a8_ptq.tflite"),
    "st_dense_freq_afd_test_bench_8x512x1_float32": os.path.join(CHECKPOINT_STORAGE_URL_AFD, "st_dense_freq_afd_test_bench_8x512x1_float32.keras"),
    "st_dense_freq_afd_test_bench_8x512x1_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_AFD, "st_dense_freq_afd_test_bench_8x512x1_w8a8_ptq.tflite"),

}