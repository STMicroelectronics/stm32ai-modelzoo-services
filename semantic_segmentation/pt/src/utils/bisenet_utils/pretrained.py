# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import torch

def load_bisenet_backbone(model, backbone_path):
    """
    Load official BiSeNetV2 backbone weights from a local checkpoint.
    """

    print(f"Loading BiSeNetV2 backbone weights from {backbone_path}")

    state = torch.load(backbone_path, map_location="cpu")

    for name, child in model.named_children():
        if name in state:
            child.load_state_dict(state[name], strict=True)
            print(f"Loaded pretrained block: {name}")
        else:
            print(f"Skipping {name}: not found in checkpoint")

    return model