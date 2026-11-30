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
    # darknet
    "darknettiny_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "darknettiny_pt_imagenet_3x224x224_float32.onnx"),
    "darknettiny_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "darknettiny_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # dla
    "dla46c_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "dla46c_pt_imagenet_3x224x224_float32.onnx"),
    "dla46c_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "dla46c_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "dla46xc_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "dla46xc_pt_imagenet_3x224x224_float32.onnx"),
    "dla46xc_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "dla46xc_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "dla60xc_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "dla60xc_pt_imagenet_3x224x224_float32.onnx"),
    "dla60xc_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "dla60xc_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # fd_mobilenet
    "fdmobilenet_a025_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "fdmobilenet_a025_pt_imagenet_3x224x224_float32.onnx"),
    "fdmobilenet_a025_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "fdmobilenet_a025_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "fdmobilenet_a050_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "fdmobilenet_a050_pt_imagenet_3x224x224_float32.onnx"),
    "fdmobilenet_a050_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "fdmobilenet_a050_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "fdmobilenet_a075_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "fdmobilenet_a075_pt_imagenet_3x224x224_float32.onnx"),
    "fdmobilenet_a075_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "fdmobilenet_a075_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # hardnet39ds
    "hardnet39ds_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "hardnet39ds_pt_imagenet_3x224x224_float32.onnx"),
    "hardnet39ds_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "hardnet39ds_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # mnasnet
    "mnasnet_d050_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mnasnet_d050_pt_imagenet_3x224x224_float32.onnx"),
    "mnasnet_d050_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mnasnet_d050_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # mobilenet
    "mobilenet_a025_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenet_a025_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenet_a025_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenet_a025_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenet_a050_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenet_a050_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenet_a050_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenet_a050_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenet_a075_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenet_a075_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenet_a075_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenet_a075_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetb_a025_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetb_a025_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenetb_a025_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetb_a025_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetb_a050_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetb_a050_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenetb_a050_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetb_a050_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetb_a075_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetb_a075_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenetb_a075_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetb_a075_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # mobilenetv2
    "mobilenetv2_a025_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a025_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenetv2_a025_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a025_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv2_a050_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a050_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenetv2_a050_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a050_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv2_a075_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a075_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenetv2_a075_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a075_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv2_a100_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a100_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenetv2_a100_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_a100_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv2b_a025_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2b_a025_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenetv2b_a025_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2b_a025_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv2b_a050_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2b_a050_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenetv2b_a050_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2b_a050_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv2b_a075_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2b_a075_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenetv2b_a075_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2b_a075_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv2b_a100_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2b_a100_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenetv2b_a100_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2b_a100_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "mobilenetv2_w035_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_w035_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenetv2_w035_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv2_w035_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # mobilenetv4
    "mobilenetv4small_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv4small_pt_imagenet_3x224x224_float32.onnx"),
    "mobilenetv4small_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "mobilenetv4small_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # peleenet
    "peleenet_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "peleenet_pt_imagenet_3x224x224_float32.onnx"),
    "peleenet_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "peleenet_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # preresnet18
    "preresnet18_a025_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "preresnet18_a025_pt_imagenet_3x224x224_float32.onnx"),
    "preresnet18_a025_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "preresnet18_a025_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # proxylessnas
    "proxylessnas_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "proxylessnas_pt_imagenet_3x224x224_float32.onnx"),
    "proxylessnas_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "proxylessnas_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # regnetx002
    "regnetx002_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "regnetx002_pt_imagenet_3x224x224_float32.onnx"),
    "regnetx002_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "regnetx002_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # resnet18wd4
    "resnet18wd4_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "resnet18wd4_pt_imagenet_3x224x224_float32.onnx"),
    "resnet18wd4_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "resnet18wd4_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # semnasnet100
    "semnasnet100_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "semnasnet100_pt_imagenet_3x224x224_float32.onnx"),
    "semnasnet100_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "semnasnet100_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # shufflenetv2
    "shufflenetv2_x050_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "shufflenetv2_x050_pt_imagenet_3x224x224_float32.onnx"),
    "shufflenetv2_x050_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "shufflenetv2_x050_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "shufflenetv2_x100_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "shufflenetv2_x100_pt_imagenet_3x224x224_float32.onnx"),
    "shufflenetv2_x100_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "shufflenetv2_x100_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "shufflenetv2b_x050_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "shufflenetv2b_x050_pt_imagenet_3x224x224_float32.onnx"),
    "shufflenetv2b_x050_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "shufflenetv2b_x050_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "shufflenetv2b_x100_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "shufflenetv2b_x100_pt_imagenet_3x224x224_float32.onnx"),
    "shufflenetv2b_x100_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "shufflenetv2b_x100_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # sqnxt23
    "sqnxt23_x100_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "sqnxt23_x100_pt_imagenet_3x224x224_float32.onnx"),
    "sqnxt23_x100_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "sqnxt23_x100_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "sqnxt23_x150_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "sqnxt23_x150_pt_imagenet_3x224x224_float32.onnx"),
    "sqnxt23_x150_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "sqnxt23_x150_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "sqnxt23_x200_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "sqnxt23_x200_pt_imagenet_3x224x224_float32.onnx"),
    "sqnxt23_x200_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "sqnxt23_x200_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "sqnxt23v5_x100_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "sqnxt23v5_x100_pt_imagenet_3x224x224_float32.onnx"),
    "sqnxt23v5_x100_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "sqnxt23v5_x100_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "sqnxt23v5_x150_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "sqnxt23v5_x150_pt_imagenet_3x224x224_float32.onnx"),
    "sqnxt23v5_x150_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "sqnxt23v5_x150_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "sqnxt23v5_x200_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "sqnxt23v5_x200_pt_imagenet_3x224x224_float32.onnx"),
    "sqnxt23v5_x200_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "sqnxt23v5_x200_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # squeezenet
    "squeezenetv10_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "squeezenetv10_pt_imagenet_3x224x224_float32.onnx"),
    "squeezenetv10_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "squeezenetv10_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # st_resnet
    "st_resnetmicro_actrelu_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_resnetmicro_actrelu_pt_imagenet_3x224x224_float32.onnx"),
    "st_resnetmicro_actrelu_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_resnetmicro_actrelu_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "st_resnetmilli_actrelu_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_resnetmilli_actrelu_pt_imagenet_3x224x224_float32.onnx"),
    "st_resnetmilli_actrelu_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_resnetmilli_actrelu_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "st_resnetnano_actrelu_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_resnetnano_actrelu_pt_imagenet_3x224x224_float32.onnx"),
    "st_resnetnano_actrelu_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_resnetnano_actrelu_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "st_resnetpico_actrelu_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_resnetpico_actrelu_pt_imagenet_3x224x224_float32.onnx"),
    "st_resnetpico_actrelu_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_resnetpico_actrelu_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "st_resnettiny_actrelu_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_resnettiny_actrelu_pt_imagenet_3x224x224_float32.onnx"),
    "st_resnettiny_actrelu_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_resnettiny_actrelu_pt_imagenet_3x224x224_w8a8_ptq.onnx"),

    # st_navit
    "st_navit_pt_imagenet_3x224x224_float32": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_navit_pt_imagenet_3x224x224_float32.onnx"),
    "st_navit_pt_imagenet_3x224x224_w8a8_ptq": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_navit_pt_imagenet_3x224x224_w8a8_ptq.onnx"),
    "st_navit_pt_imagenet_3x224x224_w8a8a16_ptq_qmn": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_navit_pt_imagenet_3x224x224_w8a8a16_ptq_qmn.onnx"),
    "st_navit_pt_imagenet_3x224x224_w8a16_ptq_qmn": os.path.join(CHECKPOINT_STORAGE_URL_IC, "st_navit_pt_imagenet_3x224x224_w8a16_ptq_qmn.onnx"),
}