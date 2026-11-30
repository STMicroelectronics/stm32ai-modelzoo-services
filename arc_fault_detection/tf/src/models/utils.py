# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from omegaconf import DictConfig


def prepare_kwargs_for_model(cfg: DictConfig):
    '''
    Prepare keyword arguments for model instantiation based on configuration.

    `input_shape` plus every key under `cfg.model.arch_params` are forwarded as-is,
    so any custom architecture parameter (e.g. `dropout`, `dense_units`) just needs a
    matching key in `arch_params` and a matching argument (or `**kwargs`) in the model
    function - no config-parsing changes needed, whatever the parameter name.

    Args:
        cfg (DictConfig): Configuration dictionary.
    Returns:
        dict: Keyword arguments for model instantiation.
    '''
    model_kwargs = {'input_shape': getattr(cfg.model, 'input_shape', None)}
    arch_params = getattr(cfg.model, 'arch_params', None)
    if arch_params:
        model_kwargs.update(arch_params)
    return model_kwargs
