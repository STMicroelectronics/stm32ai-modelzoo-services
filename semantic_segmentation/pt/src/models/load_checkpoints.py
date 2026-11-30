# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from urllib.parse import urljoin
from common.model_utils.torch_utils import load_pretrained_weights
from common.utils.models_utils import get_model_key

def load_checkpoint(model, cfg, model_checkpoints, storage_url):
    """
    Load pretrained weights into an already-defined model.
    """

    dataset = cfg.model.pretrained_dataset_name.lower()
    model_name = cfg.model.model_name

    # Highest priority: explicit checkpoint path
    if getattr(cfg.model, "model_path", None):
        ckpt_path = cfg.model.model_path
        model = load_pretrained_weights(model, str(ckpt_path))
        print(f"Loaded {model_name} from {ckpt_path}")
        return model

    checkpoint_key = get_model_key(cfg)

    if checkpoint_key not in model_checkpoints:
        raise ValueError(
            f"No checkpoint found for {checkpoint_key}"
        )

    ckpt_path = urljoin(storage_url + "/", model_checkpoints[checkpoint_key])
    model = load_pretrained_weights(model, str(ckpt_path))

    print(f"Loaded {model_name} pretrained on {dataset}")

    return model