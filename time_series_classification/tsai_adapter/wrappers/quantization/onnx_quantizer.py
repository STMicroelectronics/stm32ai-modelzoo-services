# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.quantizer_registry import QUANTIZER_WRAPPER_REGISTRY
from time_series_classification.tsai_adapter.src.quantization import OnnxPTQQuantizer

__all__ = ["OnnxPTQQuantizer"]

QUANTIZER_WRAPPER_REGISTRY.register(
    quantizer_name="onnx_quantizer",
    framework="torch",
    use_case="time_series_classification",
)(OnnxPTQQuantizer)