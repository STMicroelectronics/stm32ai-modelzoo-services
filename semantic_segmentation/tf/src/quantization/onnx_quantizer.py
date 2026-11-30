#  *---------------------------------------------------------------------------------------------*/
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/
import numpy as np

from common.quantization.onnx_quantizer_base import BaseOnnxPTQQuantizer
from common.quantization.datareaders import DataReader
from semantic_segmentation.tf.src.evaluation.onnx_evaluator import ONNXModelEvaluator
from semantic_segmentation.tf.src.evaluation.keras_evaluator import KerasModelEvaluator


class OnnxPTQQuantizer(BaseOnnxPTQQuantizer):
    """ONNX Post-Training Quantization (PTQ) for semantic segmentation."""
    onnx_evaluator_cls = ONNXModelEvaluator
    keras_evaluator_cls = KerasModelEvaluator
    data_reader_cls = DataReader
    metric_name = 'mIoU'

    def _postproc_evaluation_metric(self, metric_value):
        """Returns the mIoU (in %) from the evaluator metrics dictionary."""
        metric = metric_value[2] # 0 -> accuracy, 1 -> avgIoU, 2 -> mIoU
        metric = np.round(metric * 100.0, 2)
        return metric