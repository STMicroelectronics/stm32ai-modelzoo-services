# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.quantization.onnx_quantizer_base import BaseOnnxPTQQuantizer
from common.quantization.datareaders import DataReader
from arc_fault_detection.tf.src.evaluation.onnx_evaluator import AFDONNXEvaluator
from arc_fault_detection.tf.src.evaluation.keras_evaluator import AFDKerasEvaluator


class OnnxPTQQuantizer(BaseOnnxPTQQuantizer):
    """ONNX Post-Training Quantization (PTQ) for arc fault detection."""
    onnx_evaluator_cls = AFDONNXEvaluator
    keras_evaluator_cls = AFDKerasEvaluator
    data_reader_cls = DataReader
    metric_name = 'acc'
    input_channels_last = True
