# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.evaluator_registry import EVALUATOR_WRAPPER_REGISTRY

from image_classification.tf.src.evaluation.autodnn_evaluator import AutoDNNModelEvaluator

__all__ = ['AutoDNNModelEvaluator']

# Register the AutoDNN Evaluator class from another folder
EVALUATOR_WRAPPER_REGISTRY.register(
    evaluator_name="autodnn_evaluator",
    framework="tf",
    use_case="image_classification"
)(AutoDNNModelEvaluator)