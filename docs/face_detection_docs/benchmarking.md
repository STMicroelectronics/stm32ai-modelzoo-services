# Face Detection model benchmarking

Face Detection model benchmarking supports Keras, TFLite, and ONNX models. The shared guide explains the workflow, tool selection, configuration, run commands, and results: [STM32 model benchmarking](../common/benchmarking.md).

Ready-to-use YAML examples are available in the Face Detection configuration folder:

- [Benchmarking configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/face_detection/config_file_examples/benchmarking_config.yaml): the quantized BlazeFace Front model on the STM32N6570-DK board.
- **Evaluation, quantization, and benchmarking (`chain_eqeb`):** [chain_eqeb_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/face_detection/config_file_examples/chain_eqeb_config.yaml).

Update the configuration for your model and target, then follow the common guide to run benchmarking.

## Face Detection specifics

- `model.model_type` is required, also when you use `model_path`.
- A `preprocessing` section is required (with `rescaling`). The `dataset` and `postprocessing` sections are not needed, except `dataset.dataset_name` or `model.pretrained_dataset_name` when you select a pretrained model by name (see the [Models guide](models.md)).
- `chain_qb` has no Face Detection example file: copy [chain_eqeb_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/face_detection/config_file_examples/chain_eqeb_config.yaml) and set `operation_mode: chain_qb`.
- The Face Detection models of the zoo are provided for the STM32N6 series; their footprints and inference times can be found in the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models).
