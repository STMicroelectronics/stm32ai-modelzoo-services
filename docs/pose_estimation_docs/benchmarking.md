# Pose Estimation model benchmarking

Pose Estimation model benchmarking supports Keras, TFLite, and ONNX models. The shared guide explains the workflow, tool selection, configuration, run commands, and results: [STM32 model benchmarking](../common/benchmarking.md).

## Pose Estimation specifics

- `model.model_type` is required, also when you use `model_path`, and so is the `preprocessing` section.
- The model is either your own `model_path`, or a pretrained model selected by name, as in [benchmarking_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/benchmarking_config.yaml). In that case, the benchmarking configuration has no `dataset` section, so set `model.pretrained_dataset_name` (for example `custom_coco_person_17kpts`) together with `model_name`, `input_shape`, and `model_precision`. See the [Models guide](models.md).
- The STM32MPU boards (`STM32MP257F-EV1`, `STM32MP157F-DK2`, `STM32MP135F-DK`) can only be benchmarked with the ST Edge AI Model Bench: set `tools.stedgeai.on_cloud: True`.

## Configuration examples

Ready-to-use YAML examples are available in the Pose Estimation configuration folder:

- [Benchmarking configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/benchmarking_config.yaml)
- **Quantization followed by benchmarking (`chain_qb`):** [chain_qb_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/chain_qb_config.yaml)
- **Evaluation, quantization, evaluation, and benchmarking (`chain_eqeb`):** [chain_eqeb_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/chain_eqeb_config.yaml)
- **Training, quantization, evaluation, and benchmarking (`chain_tqeb`):** [chain_tqeb_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/chain_tqeb_config.yaml)

Update the configuration for your model and target, then follow the common guide to run benchmarking.
