#  *---------------------------------------------------------------------------------------------*/
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
import pathlib
import numpy as np
import tensorflow as tf
import tqdm
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from common.optimization import model_formatting_ptq_per_tensor
from common.utils import get_full_model_path


class BaseTFLitePTQQuantizer:
    """
    Common TensorFlow Lite Post-Training Quantization (PTQ) logic shared by all use cases.
    Subclasses may override `_fake_data_gen` and `_quantization_ds_length`.

    Args:
        cfg (DictConfig): Configuration object for quantization.
        model (tf.keras.Model): The TensorFlow model to quantize.
        dataloaders (dict): Dictionary containing datasets for quantization and testing.
    """
    keep_in_float_ops = None

    def __init__(self, cfg: DictConfig = None, model: object = None,
                 dataloaders: dict = None):
        self.cfg = cfg
        self.model = model
        self.quantization_ds = dataloaders['quantization']
        self.output_dir = HydraConfig.get().runtime.output_dir
        self.quantized_model = None
        self.log_quantization_split = True

    def _quantization_ds_length(self):
        return len(self.quantization_ds)

    def _fake_data_gen(self, input_shape):
        """Yields random samples, used when no quantization dataset is provided."""
        for _ in tqdm.tqdm(range(5)):
            data = np.random.rand(1, input_shape[0], input_shape[1], input_shape[2])
            yield [data.astype(np.float32)]

    def _representative_data_gen(self, input_shape):
        """
        Generates representative data for quantization.

        Args:
            input_shape (tuple): Shape of the model input.

        Yields:
            List[np.ndarray]: Representative data samples.
        """
        if not self.quantization_ds:
            print("[WARNING] No representative images were provided. Quantization will be performed using fake data.")
            yield from self._fake_data_gen(input_shape)
        else:
            for images, _ in tqdm.tqdm(self.quantization_ds, total=self._quantization_ds_length()):
                for image in images:
                    image = tf.cast(image, dtype=tf.float32)
                    image = tf.expand_dims(image, 0)  # Add batch dimension
                    yield [image]

    def _run_quantization(self):
        """
        Runs the quantization process and saves the quantized model.
        """
        try:
            input_shape = tuple(self.model.input.shape[1:])
        except Exception:
            input_shape = self.model.input_shape[1:]

        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)

        # Set input and output quantization types
        q_input = self.cfg.quantization.quantization_input_type
        q_output = self.cfg.quantization.quantization_output_type
        if q_input == 'int8':
            converter.inference_input_type = tf.int8
        elif q_input == 'uint8':
            converter.inference_input_type = tf.uint8
        if q_output == 'int8':
            converter.inference_output_type = tf.int8
        elif q_output == 'uint8':
            converter.inference_output_type = tf.uint8

        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: self._representative_data_gen(input_shape)

        if self.cfg.quantization.granularity == 'per_tensor':
            converter._experimental_disable_per_channel = True

        if not self.keep_in_float_ops:
            tflite_model_quantized = converter.convert()
        else:
            debug_options = tf.lite.experimental.QuantizationDebugOptions(denylisted_ops=self.keep_in_float_ops)
            debugger = tf.lite.experimental.QuantizationDebugger(converter=converter, debug_dataset=converter.representative_dataset, debug_options=debug_options)
            tflite_model_quantized = debugger.get_nondebug_quantized_model()

        tflite_model_path = get_full_model_path(cfg=self.cfg,
                                                output_extension="tflite",
                                                action="quantization")
        tflite_model_path.parent.mkdir(exist_ok=True, parents=True)
        tflite_model_path.write_bytes(tflite_model_quantized)

        # Load the quantized model as a TFLite Interpreter
        interpreter = tf.lite.Interpreter(model_path=str(tflite_model_path))
        interpreter.allocate_tensors()
        setattr(interpreter, 'model_path', str(tflite_model_path))
        self.quantized_model = interpreter

    def _prepare_quantization(self):
        """
        Prepares the model for quantization by applying optimizations if necessary.
        """
        if not isinstance(self.model, tf.keras.Model):
            raise ValueError(f"Unsupported model format: {type(self.model)}. ")

        granularity = self.cfg.quantization.granularity
        print(f'[INFO] : Quantization granularity : {granularity}')

        # Apply optimizations for per-tensor quantization if specified
        if granularity == 'per_tensor' and self.cfg.quantization.optimize:
            print("[INFO] : Optimizing the model for improved per_tensor quantization...")
            self.model = model_formatting_ptq_per_tensor(model_origin=self.model)
            models_dir = pathlib.Path(os.path.join(self.output_dir, "auxiliary_models"))
            models_dir.mkdir(exist_ok=True, parents=True)
            self.model.save(models_dir / "optimized_model.keras")

    def quantize(self):
        """
        Executes the quantization process.

        Returns:
            tf.lite.Interpreter: The quantized TFLite model as an Interpreter object.
        """
        if self.log_quantization_split:
            quant_split = getattr(self.cfg.dataset, 'quantization_split', None)
            quant_split = quant_split if quant_split else 1.0
            print(f'[INFO] : Quantizing by using {quant_split * 100} % of the provided dataset...')
        print("[INFO] : Quantizing the model ... This might take few minutes ...")
        self._prepare_quantization()
        self._run_quantization()
        print('[INFO] : Quantization complete.')
        return self.quantized_model
