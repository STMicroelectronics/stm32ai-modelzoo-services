# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.predictor_registry import PREDICTOR_WRAPPER_REGISTRY
from gaze_estimation.pt.src.prediction.onnx_predictor import ONNXModelPredictor


PREDICTOR_WRAPPER_REGISTRY.register(
    predictor_name="onnx_predictor",
    framework="torch",
    use_case="gaze_estimation",
)(ONNXModelPredictor)

__all__ = ["ONNXModelPredictor"]