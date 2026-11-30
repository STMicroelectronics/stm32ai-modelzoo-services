# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
from common.utils import CHECKPOINTS_USED_STORAGE


CHECKPOINT_STORAGE_URL_TSR = os.path.join(CHECKPOINTS_USED_STORAGE, "time_series_regression/checkpoints/")

PRETRAINED_MODEL_URLS = {
    # ── Electric Motor Temperature — single-target (pm) ──────────────────────
    # dataset_name: electric_motor_temperature  |  input_shape: [1, 50, 32]
    # ── Electric Motor Temperature — multi-target (pm, tooth, yoke, winding) ─
    # dataset_name: electric_motor_temperature_multi  |  input_shape: [1, 50, 32]
    "fcnplus_electric_motor_temperature_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplus_electric_motor_temperature_1x50x32_float32.onnx"),
    "inceptiontime_electric_motor_temperature_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "inceptiontime_electric_motor_temperature_1x50x32_float32.onnx"),
    "fcnplus_electric_motor_temperature_multi_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplus_electric_motor_temperature_multi_1x50x32_float32.onnx"),
    "inceptiontime_electric_motor_temperature_multi_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "inceptiontime_electric_motor_temperature_multi_1x50x32_float32.onnx"),
    "fcnplus_electric_motor_temperature_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplus_electric_motor_temperature_1x50x32_w8a8_ptq.onnx"),
    "fcnplus_electric_motor_temperature_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplus_electric_motor_temperature_1x50x32_w8a16_ptq_qmn.onnx"),
    "fcnplus_electric_motor_temperature_multi_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplus_electric_motor_temperature_multi_1x50x32_w8a8_ptq.onnx"),
    "fcnplus_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplus_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn.onnx"),
    "fcnplusres_electric_motor_temperature_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplusres_electric_motor_temperature_1x50x32_float32.onnx"),
    "fcnplusres_electric_motor_temperature_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplusres_electric_motor_temperature_1x50x32_w8a8_ptq.onnx"),
    "fcnplusres_electric_motor_temperature_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplusres_electric_motor_temperature_1x50x32_w8a16_ptq_qmn.onnx"),
    "fcnplusres_electric_motor_temperature_multi_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplusres_electric_motor_temperature_multi_1x50x32_float32.onnx"),
    "fcnplusres_electric_motor_temperature_multi_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplusres_electric_motor_temperature_multi_1x50x32_w8a8_ptq.onnx"),
    "fcnplusres_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplusres_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn.onnx"),
    "inceptiontime_electric_motor_temperature_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "inceptiontime_electric_motor_temperature_1x50x32_w8a8_ptq.onnx"),
    "inceptiontime_electric_motor_temperature_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "inceptiontime_electric_motor_temperature_1x50x32_w8a16_ptq_qmn.onnx"),
    "inceptiontime_electric_motor_temperature_multi_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "inceptiontime_electric_motor_temperature_multi_1x50x32_w8a8_ptq.onnx"),
    "inceptiontime_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "inceptiontime_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn.onnx"),
    "inceptiontime16_electric_motor_temperature_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "inceptiontime16_electric_motor_temperature_1x50x32_float32.onnx"),
    "inceptiontime16_electric_motor_temperature_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "inceptiontime16_electric_motor_temperature_1x50x32_w8a8_ptq.onnx"),
    "inceptiontime16_electric_motor_temperature_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "inceptiontime16_electric_motor_temperature_1x50x32_w8a16_ptq_qmn.onnx"),
    "inceptiontime16_electric_motor_temperature_multi_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "inceptiontime16_electric_motor_temperature_multi_1x50x32_float32.onnx"),
    "inceptiontime16_electric_motor_temperature_multi_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "inceptiontime16_electric_motor_temperature_multi_1x50x32_w8a8_ptq.onnx"),
    "inceptiontime16_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "inceptiontime16_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn.onnx"),
    "xcm_electric_motor_temperature_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "xcm_electric_motor_temperature_1x50x32_float32.onnx"),
    "xcm_electric_motor_temperature_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "xcm_electric_motor_temperature_1x50x32_w8a8_ptq.onnx"),
    "xcm_electric_motor_temperature_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "xcm_electric_motor_temperature_1x50x32_w8a16_ptq_qmn.onnx"),
    "xcm_electric_motor_temperature_multi_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "xcm_electric_motor_temperature_multi_1x50x32_float32.onnx"),
    "xcm_electric_motor_temperature_multi_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "xcm_electric_motor_temperature_multi_1x50x32_w8a8_ptq.onnx"),
    "xcm_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "xcm_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn.onnx"),
    "rescnn_electric_motor_temperature_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "rescnn_electric_motor_temperature_1x50x32_float32.onnx"),
    "rescnn_electric_motor_temperature_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "rescnn_electric_motor_temperature_1x50x32_w8a8_ptq.onnx"),
    "rescnn_electric_motor_temperature_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "rescnn_electric_motor_temperature_1x50x32_w8a16_ptq_qmn.onnx"),
    "rescnn_electric_motor_temperature_multi_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "rescnn_electric_motor_temperature_multi_1x50x32_float32.onnx"),
    "rescnn_electric_motor_temperature_multi_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "rescnn_electric_motor_temperature_multi_1x50x32_w8a8_ptq.onnx"),
    "rescnn_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "rescnn_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn.onnx"),
    "fcnplusres64_electric_motor_temperature_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplusres64_electric_motor_temperature_1x50x32_float32.onnx"),
    "fcnplusres64_electric_motor_temperature_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplusres64_electric_motor_temperature_1x50x32_w8a8_ptq.onnx"),
    "fcnplusres64_electric_motor_temperature_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplusres64_electric_motor_temperature_1x50x32_w8a16_ptq_qmn.onnx"),
    "fcnplusres64_electric_motor_temperature_multi_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplusres64_electric_motor_temperature_multi_1x50x32_float32.onnx"),
    "fcnplusres64_electric_motor_temperature_multi_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplusres64_electric_motor_temperature_multi_1x50x32_w8a8_ptq.onnx"),
    "fcnplusres64_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "fcnplusres64_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn.onnx"),
    "lstm_electric_motor_temperature_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "lstm_electric_motor_temperature_1x50x32_float32.onnx"),
    "lstm_electric_motor_temperature_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "lstm_electric_motor_temperature_1x50x32_w8a8_ptq.onnx"),
    "lstm_electric_motor_temperature_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "lstm_electric_motor_temperature_1x50x32_w8a16_ptq_qmn.onnx"),
    "lstm_electric_motor_temperature_multi_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "lstm_electric_motor_temperature_multi_1x50x32_float32.onnx"),
    "lstm_electric_motor_temperature_multi_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "lstm_electric_motor_temperature_multi_1x50x32_w8a8_ptq.onnx"),
    "lstm_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "lstm_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn.onnx"),
    "tcn_electric_motor_temperature_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "tcn_electric_motor_temperature_1x50x32_float32.onnx"),
    "tcn_electric_motor_temperature_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "tcn_electric_motor_temperature_1x50x32_w8a8_ptq.onnx"),
    "tcn_electric_motor_temperature_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "tcn_electric_motor_temperature_1x50x32_w8a16_ptq_qmn.onnx"),
    "tcn_electric_motor_temperature_multi_1x50x32_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "tcn_electric_motor_temperature_multi_1x50x32_float32.onnx"),
    "tcn_electric_motor_temperature_multi_1x50x32_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "tcn_electric_motor_temperature_multi_1x50x32_w8a8_ptq.onnx"),
    "tcn_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSR, "tcn_electric_motor_temperature_multi_1x50x32_w8a16_ptq_qmn.onnx"),
}
