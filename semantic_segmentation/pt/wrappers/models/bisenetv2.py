# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.model_registry import MODEL_WRAPPER_REGISTRY
from semantic_segmentation.pt.src.models.bisenet.bisenetv2 import BiSeNetV2
from semantic_segmentation.pt.src.utils.bisenet_utils.pretrained import load_bisenet_backbone
from semantic_segmentation.pt.wrappers.models.checkpoints import CHECKPOINT_STORAGE_URL_SEMSEG, MODEL_CHECKPOINTS
from semantic_segmentation.pt.src.models.load_checkpoints import load_checkpoint
from urllib.parse import urljoin

@MODEL_WRAPPER_REGISTRY.register(
    model_name="bisenetv2_pt",
    use_case="semantic_segmentation",
    framework="torch",
    has_checkpoint=True,
)
def get_bisenetv2(cfg):

    aux_mode = "eval"

    if cfg.operation_mode in ['training', 'chain_tb', 'chain_tqe', 'chain_tqeb', 'chain_tbqeb']:
        aux_mode = "train"
    model = BiSeNetV2(
        n_classes=cfg.dataset.num_classes,
        aux_mode=aux_mode,
    )
    if not getattr(cfg.model, "pretrained", False):
        backbone_path = urljoin(CHECKPOINT_STORAGE_URL_SEMSEG, MODEL_CHECKPOINTS["bisenetv2_backbone"])
        model = load_bisenet_backbone(model, backbone_path)
    else: # pretrained true
        model = load_checkpoint(model, cfg, MODEL_CHECKPOINTS, CHECKPOINT_STORAGE_URL_SEMSEG)

    return model