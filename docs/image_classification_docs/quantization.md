# Image Classification model quantization

Image Classification quantization supports Keras and ONNX models. The available quantizers are `TFlite_converter` for Keras models and `Onnx_quantizer` for Keras and ONNX models.

For the shared quantization workflow follow the [STM32 model quantization guide](../common/quantization.md).

For advanced ONNX modes—including tensor inspection, mixed-precision quantization, calibration dataset search, and Qmn/AdaQuant—see the [advanced ONNX quantization guide](../common/advanced_quantization.md).

Image Classification YAML examples are available in the public repository:

- **Standard quantization:** [TensorFlow](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/quantization_config.yaml) and [PyTorch](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples_pt/quantization_config.yaml).
- **Advanced ONNX quantization:** [Inspection](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/quantization_inspection_config.yaml), [full-auto W4/W8/A8](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/quantization_full_auto_config.yaml), [calibration dataset search](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/quantization_dataset_search_config.yaml), and [Qmn/AdaQuant](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/quantization_qmn_adaquant_config.yaml).
- **Chained services including quantization [TensorFlow]:** [chain_eqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/chain_eqe_config.yaml), [chain_eqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/chain_eqeb_config.yaml), [chain_qb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/chain_qb_config.yaml), [chain_qd](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/chain_qd_config.yaml), [chain_tqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/chain_tqe_config.yaml) and [chain_tqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/chain_tqeb_config.yaml).
- **Chained services including quantization [PyTorch]:** [chain_eqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples_pt/chain_eqe_config.yaml), [chain_eqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples_pt/chain_eqeb_config.yaml), [chain_tqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples_pt/chain_tqe_config.yaml) and [chain_tqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples_pt/chain_tqeb_config.yaml).
- **User configuration:** [TensorFlow](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/user_config.yaml) and [PyTorch](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/user_config_pt.yaml).




