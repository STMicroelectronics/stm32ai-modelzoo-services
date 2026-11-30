# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.model_registry import MODEL_WRAPPER_REGISTRY
from urllib.parse import urljoin
from semantic_segmentation.pt.src.models.stdc.st_stdcv1 import STSTDCv1
from semantic_segmentation.pt.wrappers.models.checkpoints import CHECKPOINT_STORAGE_URL_SEMSEG, MODEL_CHECKPOINTS
from semantic_segmentation.pt.src.models.load_checkpoints import load_checkpoint


@MODEL_WRAPPER_REGISTRY.register(
    model_name="st_stdcv1_pt",
    use_case="semantic_segmentation",
    framework="torch",
    has_checkpoint=True,
)
def get_st_stdcv1(cfg):
    backbone_path = urljoin(CHECKPOINT_STORAGE_URL_SEMSEG, MODEL_CHECKPOINTS["stdcv1_backbone"])
    model = STSTDCv1(
        n_classes=cfg.dataset.num_classes,
        pretrain_model=backbone_path,
        use_boundary_2=False, #static
        use_boundary_4=False, #static
        use_boundary_8=True, #static
        use_conv_last=False, #static
    )

    if getattr(cfg.model, "pretrained", False):
        model = load_checkpoint(model, cfg, MODEL_CHECKPOINTS, CHECKPOINT_STORAGE_URL_SEMSEG)

    return model
