# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.model_registry import MODEL_WRAPPER_REGISTRY
from time_series_classification.tsai_adapter.src.models.models import _STANDARD_MODEL_SPECS, _build_spec

__all__ = ["_STANDARD_MODEL_SPECS"]


def _register_model_wrapper(model_name: str):
    @MODEL_WRAPPER_REGISTRY.register(
        framework="torch",
        model_name=model_name,
        use_case="time_series_classification",
        has_checkpoint=False,
    )
    def _get_model(cfg):
        return _build_spec(cfg)

    _get_model.__name__ = f"get_{model_name}"
    return _get_model


for _model_name in _STANDARD_MODEL_SPECS:
    _register_model_wrapper(_model_name)
