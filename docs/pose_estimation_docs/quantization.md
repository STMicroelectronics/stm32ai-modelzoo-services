# Pose estimation model quantization

Pose estimation quantization supports Keras and ONNX models. The available quantizers are `TFlite_converter` for Keras models and `Onnx_quantizer` for Keras and ONNX models.

For the shared quantization workflow follow the [STM32 model quantization guide](../common/quantization.md).

For advanced ONNX modes—including tensor inspection, mixed-precision quantization, calibration dataset search, and Qmn/AdaQuant—see the [advanced ONNX quantization guide](../common/advanced_quantization.md).

Pose estimation YAML examples are available in the public repository:

- **Standard quantization:** [TensorFlow](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/quantization_config.yaml).
- **Chained services including quantization [TensorFlow]:** [chain_eqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/chain_eqe_config.yaml), [chain_eqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/chain_eqeb_config.yaml), [chain_qb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/chain_qb_config.yaml), [chain_qd](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/chain_qd_config.yaml), [chain_tqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/chain_tqe_config.yaml) and [chain_tqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/chain_tqeb_config.yaml).
- **User configuration:** [TensorFlow](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/user_config.yaml)
