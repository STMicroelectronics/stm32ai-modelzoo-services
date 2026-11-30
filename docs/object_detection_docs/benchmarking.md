# Object Detection model benchmarking

Object Detection model benchmarking supports Keras, TFLite, and ONNX models. The shared guide explains the workflow, tool selection, configuration, run commands, and results: [STM32 model benchmarking](../common/benchmarking.md).

For Object Detection, `model.model_type` is required in the configuration, also when you use `model_path`.

Ready-to-use YAML examples are available in the Object Detection configuration folder:

- [Benchmarking configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/benchmarking_config.yaml)
- [MPU benchmarking configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/benchmarking_mpu_config.yaml)
- **Quantization followed by benchmarking (`chain_qb`):** [chain_qb_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/chain_qb_config.yaml)

Update the configuration for your model and target, then follow the common guide to run benchmarking.
