# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
from common.utils import CHECKPOINTS_USED_STORAGE


CHECKPOINT_STORAGE_URL_TSC = os.path.join(CHECKPOINTS_USED_STORAGE, "time_series_classification/checkpoints/")

PRETRAINED_MODEL_URLS = {
    # ── NATOPS ───────────────────────────────────────────────────────────────
    # dataset_name: natops  |  input_shape: [1, 24, 51]
    "inceptiontimeplus17x17_natops_1x24x51_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus17x17_natops_1x24x51_float32.onnx"),
    "inceptiontimeplus17x17_natops_1x24x51_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus17x17_natops_1x24x51_w8a8_ptq.onnx"),
    "inceptiontimeplus17x17_natops_1x24x51_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus17x17_natops_1x24x51_w8a16_ptq_qmn.onnx"),
    "inceptiontimeplus47x47_natops_1x24x51_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus47x47_natops_1x24x51_float32.onnx"),
    "inceptiontimeplus47x47_natops_1x24x51_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus47x47_natops_1x24x51_w8a8_ptq.onnx"),
    "inceptiontimeplus47x47_natops_1x24x51_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus47x47_natops_1x24x51_w8a16_ptq_qmn.onnx"),
    "inceptiontimeplus62x62_natops_1x24x51_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus62x62_natops_1x24x51_float32.onnx"),
    "inceptiontimeplus62x62_natops_1x24x51_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus62x62_natops_1x24x51_w8a8_ptq.onnx"),
    "inceptiontimeplus62x62_natops_1x24x51_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus62x62_natops_1x24x51_w8a16_ptq_qmn.onnx"),
    "lstm_fcn_natops_1x24x51_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "lstm_fcn_natops_1x24x51_float32.onnx"),
    "lstm_fcn_natops_1x24x51_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "lstm_fcn_natops_1x24x51_w8a8_ptq.onnx"),
    "lstm_fcn_natops_1x24x51_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "lstm_fcn_natops_1x24x51_w8a16_ptq_qmn.onnx"),
    "omniscalecnn_natops_1x24x51_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "omniscalecnn_natops_1x24x51_float32.onnx"),
    "omniscalecnn_natops_1x24x51_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "omniscalecnn_natops_1x24x51_w8a8_ptq.onnx"),
    "omniscalecnn_natops_1x24x51_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "omniscalecnn_natops_1x24x51_w8a16_ptq_qmn.onnx"),
    "rescnn_natops_1x24x51_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "rescnn_natops_1x24x51_float32.onnx"),
    "rescnn_natops_1x24x51_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "rescnn_natops_1x24x51_w8a8_ptq.onnx"),
    "rescnn_natops_1x24x51_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "rescnn_natops_1x24x51_w8a16_ptq_qmn.onnx"),
    "resnet_natops_1x24x51_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "resnet_natops_1x24x51_float32.onnx"),
    "resnet_natops_1x24x51_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "resnet_natops_1x24x51_w8a8_ptq.onnx"),
    "resnet_natops_1x24x51_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "resnet_natops_1x24x51_w8a16_ptq_qmn.onnx"),
    "resnetplus_natops_1x24x51_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "resnetplus_natops_1x24x51_float32.onnx"),
    "resnetplus_natops_1x24x51_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "resnetplus_natops_1x24x51_w8a8_ptq.onnx"),
    "resnetplus_natops_1x24x51_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "resnetplus_natops_1x24x51_w8a16_ptq_qmn.onnx"),
    "simplecnn1d_natops_1x24x51_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "simplecnn1d_natops_1x24x51_float32.onnx"),
    "simplecnn1d_natops_1x24x51_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "simplecnn1d_natops_1x24x51_w8a8_ptq.onnx"),
    "simplecnn1d_natops_1x24x51_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "simplecnn1d_natops_1x24x51_w8a16_ptq_qmn.onnx"),
    "xcm_natops_1x24x51_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xcm_natops_1x24x51_float32.onnx"),
    "xcm_natops_1x24x51_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xcm_natops_1x24x51_w8a8_ptq.onnx"),
    "xcm_natops_1x24x51_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xcm_natops_1x24x51_w8a16_ptq_qmn.onnx"),
    "xresnet1d18plus_natops_1x24x51_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d18plus_natops_1x24x51_float32.onnx"),
    "xresnet1d18plus_natops_1x24x51_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d18plus_natops_1x24x51_w8a8_ptq.onnx"),
    "xresnet1d18plus_natops_1x24x51_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d18plus_natops_1x24x51_w8a16_ptq_qmn.onnx"),
    "xresnet1d34_natops_1x24x51_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d34_natops_1x24x51_float32.onnx"),
    "xresnet1d34_natops_1x24x51_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d34_natops_1x24x51_w8a8_ptq.onnx"),
    "xresnet1d34_natops_1x24x51_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d34_natops_1x24x51_w8a16_ptq_qmn.onnx"),
    "xresnet1d34plus_natops_1x24x51_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d34plus_natops_1x24x51_float32.onnx"),
    "xresnet1d34plus_natops_1x24x51_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d34plus_natops_1x24x51_w8a8_ptq.onnx"),
    "xresnet1d34plus_natops_1x24x51_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d34plus_natops_1x24x51_w8a16_ptq_qmn.onnx"),
    # ── Custom Home Devices ──────────────────────────────────────────────────
    # dataset_name: custom_home_devices  |  input_shape: [1, 1, 720]
    "fcn_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "fcn_custom_home_devices_1x1x720_float32.onnx"),
    "fcn_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "fcn_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "fcn_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "fcn_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "fcnplus_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "fcnplus_custom_home_devices_1x1x720_float32.onnx"),
    "fcnplus_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "fcnplus_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "fcnplus_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "fcnplus_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "fcnplusres_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "fcnplusres_custom_home_devices_1x1x720_float32.onnx"),
    "fcnplusres_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "fcnplusres_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "fcnplusres_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "fcnplusres_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "fcnplusres64_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "fcnplusres64_custom_home_devices_1x1x720_float32.onnx"),
    "fcnplusres64_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "fcnplusres64_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "fcnplusres64_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "fcnplusres64_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "inceptiontime_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontime_custom_home_devices_1x1x720_float32.onnx"),
    "inceptiontime_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontime_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "inceptiontime_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontime_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "inceptiontime16_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontime16_custom_home_devices_1x1x720_float32.onnx"),
    "inceptiontime16_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontime16_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "inceptiontime16_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontime16_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "inceptiontimeplus_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus_custom_home_devices_1x1x720_float32.onnx"),
    "inceptiontimeplus_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "inceptiontimeplus_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "inceptiontimeplus17x17_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus17x17_custom_home_devices_1x1x720_float32.onnx"),
    "inceptiontimeplus17x17_custom_home_devices_1x1x720_w8a8_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus17x17_custom_home_devices_1x1x720_w8a8_ptq_qmn.onnx"),
    "inceptiontimeplus17x17_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus17x17_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "inceptiontimeplus62x62_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus62x62_custom_home_devices_1x1x720_float32.onnx"),
    "inceptiontimeplus62x62_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus62x62_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "inceptiontimeplus62x62_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "inceptiontimeplus62x62_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "multiinceptiontimeplus_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "multiinceptiontimeplus_custom_home_devices_1x1x720_float32.onnx"),
    "multiinceptiontimeplus_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "multiinceptiontimeplus_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "multiinceptiontimeplus_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "multiinceptiontimeplus_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "omniscalecnn_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "omniscalecnn_custom_home_devices_1x1x720_float32.onnx"),
    "omniscalecnn_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "omniscalecnn_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "omniscalecnn_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "omniscalecnn_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "rescnn_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "rescnn_custom_home_devices_1x1x720_float32.onnx"),
    "rescnn_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "rescnn_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "rescnn_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "rescnn_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "resnet_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "resnet_custom_home_devices_1x1x720_float32.onnx"),
    "resnet_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "resnet_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "resnet_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "resnet_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "resnetplus_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "resnetplus_custom_home_devices_1x1x720_float32.onnx"),
    "resnetplus_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "resnetplus_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "resnetplus_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "resnetplus_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "xresnet1d18_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d18_custom_home_devices_1x1x720_float32.onnx"),
    "xresnet1d18_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d18_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "xresnet1d18_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d18_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "xresnet1d18plus_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d18plus_custom_home_devices_1x1x720_float32.onnx"),
    "xresnet1d18plus_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d18plus_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "xresnet1d18plus_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d18plus_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "xresnet1d34_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d34_custom_home_devices_1x1x720_float32.onnx"),
    "xresnet1d34_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d34_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "xresnet1d34_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d34_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
    "xresnet1d34plus_custom_home_devices_1x1x720_float32":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d34plus_custom_home_devices_1x1x720_float32.onnx"),
    "xresnet1d34plus_custom_home_devices_1x1x720_w8a8_ptq":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d34plus_custom_home_devices_1x1x720_w8a8_ptq.onnx"),
    "xresnet1d34plus_custom_home_devices_1x1x720_w8a16_ptq_qmn":
        os.path.join(CHECKPOINT_STORAGE_URL_TSC, "xresnet1d34plus_custom_home_devices_1x1x720_w8a16_ptq_qmn.onnx"),
}
