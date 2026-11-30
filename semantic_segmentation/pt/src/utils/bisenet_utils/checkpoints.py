# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import torch

def load_pretrained_weights(
    model,
    checkpoint_path,
    strict=False,
):

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    model.load_state_dict(
        state_dict,
        strict=strict,
    )

    return model