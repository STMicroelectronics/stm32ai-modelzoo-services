#  *---------------------------------------------------------------------------------------------*/
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/
from common.quantization.onnx_quantizer_base import BaseOnnxPTQQuantizer
from common.quantization.datareaders import DataReader
from image_classification.tf.src.evaluation.onnx_evaluator import ONNXModelEvaluator
from image_classification.tf.src.evaluation.keras_evaluator import KerasModelEvaluator


class OnnxPTQQuantizer(BaseOnnxPTQQuantizer):
    """ONNX Post-Training Quantization (PTQ) for image classification."""
    onnx_evaluator_cls = ONNXModelEvaluator
    keras_evaluator_cls = KerasModelEvaluator
    data_reader_cls = DataReader
    metric_name = 'acc'

    quark_default_options = {
        "EnableQuarkPatches": False,
        # ####### BEGIN ACCUMULATOR RANGE #######
        "AccumulatorRange": False,
        # ####### END ACCUMULATOR RANGE #######
    }
    adaquant_default_options = {
        "num_iterations": 500,
        "batch_size": 1, #32,
        "update_bias": False, #True,
    }
    
    def _postproc_evaluation_metric(self, metric_value):
        """
            Converts the evaluator output into a single float metric. For IC (Image Classification) 
            it is identity by default.
        """
        return metric_value