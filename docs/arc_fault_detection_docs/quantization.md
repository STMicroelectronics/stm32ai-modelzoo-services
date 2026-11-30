# Arc Fault Detection (AFD) model quantization

Arc Fault Detection (AFD) quantization supports Keras and ONNX models. The available quantizers are `TFlite_converter` for Keras models and `Onnx_quantizer` for Keras and ONNX models.

For the shared quantization workflow follow the [STM32 model quantization guide](../common/quantization.md).

For advanced ONNX modes—including tensor inspection, mixed-precision quantization, calibration dataset search, and Qmn/AdaQuant—see the [advanced ONNX quantization guide](../common/advanced_quantization.md).

Arc Fault Detection YAML examples are available in the public repository:

- **Standard quantization:** [TensorFlow](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/quantization_config.yaml)

- **User configuration:** [TensorFlow](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/user_config.yaml)

Please, note that calibration dataset search is not supported for AFD models yet.




