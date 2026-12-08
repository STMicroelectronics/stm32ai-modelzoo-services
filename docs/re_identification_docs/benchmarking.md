# Re-Identification STM32 model benchmarking

Re-Identification model benchmarking supports Keras, TFLite, and ONNX models. The shared guide explains the workflow, tool selection, configuration, run commands, and results: [STM32 model benchmarking](../common/benchmarking.md).

Ready-to-use YAML examples are available in the Re-Identification configuration directory:

- [Benchmarking configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/re_identification/config_file_examples/benchmarking_config.yaml)
- **Quantization followed by benchmarking (`chain_qb`):** [chain_qb_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/re_identification/config_file_examples/chain_qb_config.yaml)

Update the configuration for your model and target, then follow the common guide to run benchmarking.
