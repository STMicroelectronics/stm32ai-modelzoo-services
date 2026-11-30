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

from gaze_estimation.pt.src.evaluation.onnx_evaluator import ONNXModelEvaluator


class OnnxPTQQuantizer(BaseOnnxPTQQuantizer):
    """ONNX Post-Training Quantization (PTQ) for gaze estimation."""
    onnx_evaluator_cls = ONNXModelEvaluator
    labels_included = False
    data_reader_cls = DataReader

    def _postproc_evaluation_metric(self, metric_value):
        """
            Converts the evaluator output into a single float metric. For GE (Gaze Estimation) 
            it is identity by default.
        """
        return metric_value