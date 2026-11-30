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
from pose_estimation.tf.src.evaluation.onnx_evaluator import ONNXModelEvaluator
from pose_estimation.tf.src.evaluation.keras_evaluator import KerasModelEvaluator


class OnnxPTQQuantizer(BaseOnnxPTQQuantizer):
    """ONNX Post-Training Quantization (PTQ) for pose estimation."""
    onnx_evaluator_cls = ONNXModelEvaluator
    keras_evaluator_cls = KerasModelEvaluator
    data_reader_cls = DataReader
    metric_name = 'meanOKS' # mAp@0.5 or avgmAp if the model is of type 'yolo_mpe' or meanOKS if model is of type 'heatmaps_spe' or 'spe'

    def _postproc_evaluation_metric(self, metric_value):
        """Returns the meanOKS (in %) from the evaluator metrics dictionary."""
        if isinstance(metric_value, list):
            # type 'yolo_mpe'
            if self.metric_name == 'mAp@0.5':
                metric = metric_value[0]
            elif self.metric_name == 'avgmAp':
                metric = np.mean(metric_value)
            else:
                raise ValueError("Unsupported metric name: {}".format(self.metric_name))
        elif isinstance(metric_value, np.float32):
            # type 'heatmaps_spe' or 'spe'
            if self.metric_name == 'meanOKS':
                metric = metric_value
            else:
                raise ValueError("Unsupported metric name for integer metric value: {}".format(self.metric_name))
        else:
            raise ValueError("Unsupported type for metric value: {}".format(type(metric_value)))

        metric = np.round(metric * 100.0, 2)
        return metric
