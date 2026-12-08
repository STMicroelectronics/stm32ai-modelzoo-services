# Gaze Estimation STM32 model benchmarking

gaze estimation model benchmarking supports Keras, TFLite, and ONNX models. The shared guide explains the workflow, tool selection, configuration, run commands, and results: [STM32 model benchmarking](../common/benchmarking.md).

Ready-to-use YAML examples are available in the gaze estimation configuration directory:

- [Benchmarking configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/gaze_estimation/config_file_examples_pt/benchmarking_config.yaml)
- **Quantization followed by benchmarking (`chain_qb`):** [chain_qb_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/gaze_estimation/config_file_examples_pt/chain_qb.yaml)

Update the configuration for your model and target, then follow the common guide to run benchmarking.
