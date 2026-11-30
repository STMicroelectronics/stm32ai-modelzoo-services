# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.evaluator_registry import EVALUATOR_WRAPPER_REGISTRY
from time_series_regression.tsai_adapter.src.evaluation import TsaiOnnxRegressionEvaluator

__all__ = ["TsaiOnnxRegressionEvaluator"]

EVALUATOR_WRAPPER_REGISTRY.register(
    evaluator_name="onnx_evaluator",
    framework="torch",
    use_case="time_series_regression",
)(TsaiOnnxRegressionEvaluator)