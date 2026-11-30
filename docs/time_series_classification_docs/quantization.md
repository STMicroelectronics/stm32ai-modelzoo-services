# Time Series Classification model quantization

Time Series Classification quantization supports float ONNX models exported by the training service or loaded from the model zoo. The available quantizer is `Onnx_quantizer`, which applies post-training quantization (PTQ) and saves a QDQ `.onnx` model.

For the shared ONNX quantization workflow, follow the [STM32 model quantization guide](../common/quantization.md).

For advanced ONNX modes, including AdaQuant and Qmn, see the [advanced ONNX quantization guide](../common/advanced_quantization.md).

Time Series Classification YAML examples are available in the public repository:

- **Standard quantization:** [quantization_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/quantization_config.yaml).
- **Chained services with quantization:** [chain_tqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/chain_tqe_config.yaml), [chain_eqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/chain_eqe_config.yaml), [chain_eqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/chain_eqeb_config.yaml), [chain_qb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/chain_qb_config.yaml), and [chain_tbqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/chain_tbqeb_config.yaml).

