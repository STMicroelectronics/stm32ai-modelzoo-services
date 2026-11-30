#  *---------------------------------------------------------------------------------------------*/
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/
import numpy as np
import onnxruntime
import tensorflow as tf

from common.quantization.onnx_quantizer_base import BaseOnnxPTQQuantizer
from common.quantization.datareaders import DataReader
from audio_event_detection.tf.src.evaluation.onnx_evaluator import AEDONNXEvaluator
from audio_event_detection.tf.src.evaluation.keras_evaluator import AEDKerasEvaluator


class AEDDataReader(DataReader):
    """
    Calibration data reader that transposes 4D samples between NCHW and NHWC when their layout does not
    match the model input. Some common code (e.g. tensors inspection) always provides NCHW samples.
    """
    def __init__(self, quantization_samples, model_path: str):
        if quantization_samples is not None and np.ndim(quantization_samples) == 4:
            model_shape = list(onnxruntime.InferenceSession(model_path, None).get_inputs()[0].shape)[1:]
            samples_shape = list(quantization_samples.shape[1:])
            if len(model_shape) == 3 and model_shape != samples_shape:
                for perm in ((0, 2, 3, 1), (0, 3, 1, 2)):
                    if [quantization_samples.shape[p] for p in perm[1:]] == model_shape:
                        quantization_samples = np.transpose(quantization_samples, perm)
                        break
        super().__init__(quantization_samples=quantization_samples, model_path=model_path)


class OnnxPTQQuantizer(BaseOnnxPTQQuantizer):
    """ONNX Post-Training Quantization (PTQ) for audio event detection."""
    onnx_evaluator_cls = AEDONNXEvaluator
    keras_evaluator_cls = AEDKerasEvaluator
    data_reader_cls = AEDDataReader
    metric_name = 'clip_acc' # 'patch_acc'
    # Keras models are converted channels-last with a batch size of 1 (see _quantize_keras_model)
    input_channels_last = True

    def _quantize_keras_model(self):
        """
            Converts the Keras model channels-last with a static batch size of 1. 
            This is a workaround to avoid the introduction of Reshapes by Tf2onnx which would
            not be quantized and make stedgeai expect float input when the aed applis provide int8 input
        """
        keras_model = self.model
        batch1_input = tf.keras.Input(batch_shape=(1,) + tuple(keras_model.inputs[0].shape[1:]))
        batch1_model = tf.keras.models.clone_model(
            keras_model, input_tensors=tf.nest.pack_sequence_as(keras_model.input, [batch1_input]))
        batch1_model.set_weights(keras_model.get_weights())
        # tf2onnx reloads the model from its path and only takes the input signature from batch1_model
        setattr(batch1_model, 'model_path', keras_model.model_path)
        self.model = batch1_model
        try:
            super()._quantize_keras_model()
        finally:
            self.model = keras_model

    quark_default_options = {
        "EnableQuarkPatches": True,
        # ####### BEGIN ACCUMULATOR RANGE #######
        "AccumulatorRange": True,
        # ####### END ACCUMULATOR RANGE #######
    }
    adaquant_default_options = {
        "num_iterations": 500,
        "batch_size": 32,
        "update_bias": True,
    }
    
    def _postproc_evaluation_metric(self, metric_value):
        """
            For AED (Audio Event Detection) reports only clip_level_accuracy. 
        """
        metric = metric_value[1] # 0 -> patch_level_accuracy, 1 -> clip_level_accuracy if available
        return metric