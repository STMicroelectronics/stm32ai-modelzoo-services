# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.predictor_registry import PREDICTOR_WRAPPER_REGISTRY
from time_series_classification.tsai_adapter.src.prediction import TsaiOnnxClassificationPredictor

__all__ = ["TsaiOnnxClassificationPredictor"]

PREDICTOR_WRAPPER_REGISTRY.register(
    predictor_name="onnx_predictor",
    framework="torch",
    use_case="time_series_classification",
)(TsaiOnnxClassificationPredictor)