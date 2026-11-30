# Image Classification model benchmarking

Image Classification model benchmarking supports Keras, TFLite, and ONNX models. The shared guide explains the workflow, tool selection, configuration, run commands, and results: [STM32 model benchmarking](../common/benchmarking.md).

Ready-to-use YAML examples are available in the Image Classification configuration folder:

- [Benchmarking configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/benchmarking_config.yaml)
- [MPU benchmarking configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/benchmarking_mpu_config.yaml)


Update the configuration for your model and target, then follow the common guide to run benchmarking.

Select the model of your choice after having compared the model accuracy and performances on various targets: [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models).
Download model files package which contains example YAML that can help filling `model` of your YAML. 

