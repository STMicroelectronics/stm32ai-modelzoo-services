# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from .models import TsaiModelSpec, _MODEL_SPECS, _STANDARD_MODEL_SPECS, _CUSTOM_MODEL_SPECS, _build_spec
from .custom_models import SimpleCNN1dRegressor, DeepPMSM_CNN

__all__ = [
    "TsaiModelSpec",
    "_MODEL_SPECS",
    "_STANDARD_MODEL_SPECS",
    "_CUSTOM_MODEL_SPECS",
    "_build_spec",
    "SimpleCNN1dRegressor",
    "DeepPMSM_CNN",
]
