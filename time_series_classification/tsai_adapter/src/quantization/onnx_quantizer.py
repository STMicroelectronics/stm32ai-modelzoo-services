# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import numpy as np
from common.quantization.datareaders import DataReader
from common.quantization.onnx_quantizer_base import BaseOnnxPTQQuantizer
from time_series_classification.tsai_adapter.src.evaluation.onnx_evaluator import TsaiOnnxClassificationEvaluator


class OnnxPTQQuantizer(BaseOnnxPTQQuantizer):
    """TSR defaults for the shared ONNX PTQ quantizer."""

    onnx_evaluator_cls = TsaiOnnxClassificationEvaluator
    keras_evaluator_cls = None
    data_reader_cls = DataReader
    metric_name = "accuracy"

    quark_default_options = {
        "EnableQuarkPatches": True,
        # ####### BEGIN ACCUMULATOR RANGE #######
        "AccumulatorRange": True,
        # ####### END ACCUMULATOR RANGE #######
    }
    adaquant_default_options = {
        "num_iterations": 100,
        "batch_size": 32,
        "update_bias": True,
    }

    def _postproc_evaluation_metric(self, metric_value):
        if not isinstance(metric_value, dict) or "accuracy" not in metric_value:
            raise TypeError("TSC ONNX evaluator must return a metrics dict containing 'accuracy'.")
        return np.round(metric_value["accuracy"] * 100.0, 2)
