# Gaze estimation STM32 model zoo

Gaze estimation predicts **pitch and yaw in radians** from prepared face crops. The services provide PyTorch training and ONNX evaluation, prediction, post-training quantization (PTQ), and benchmarking. Accuracy is measured by **mean angular error in degrees**, where lower is better.

## Before you start

Follow the repository [getting-started guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/getting_started.md) and activate its environment. Prepare your dataset and checkpoints separately, then update the paths in the [PyTorch YAML examples](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/gaze_estimation/config_file_examples_pt). Commands in the guides run from the `gaze_estimation` directory.

Training, evaluation, and calibration use ETH-XGaze-compatible HDF5 face patches. Prediction reads cropped JPG, JPEG, PNG, or BMP images. These services do not detect faces, normalize raw camera frames geometrically, or map gaze to a calibrated screen point.

## Operation modes

Use `operation_mode` to select one service or a supported chain. In chain names, `t` means training, `e` evaluation, `q` quantization, and `b` benchmarking.

| `operation_mode` | Operations |
| --- | --- |
| `training` | Train a gaze model, export the best checkpoint to ONNX, and evaluate on validation data. |
| `evaluation` | Evaluate a float or supported QDQ ONNX model against gaze labels. |
| `prediction` | Predict gaze for cropped face images and save CSV results and visualizations. |
| `quantization` | Apply default ONNX PTQ using representative calibration faces. |
| `benchmarking` | Analyze memory/computation or measure performance through an available cloud board benchmark. |
| `chain_tqe` | Train → evaluate FP32 → quantize → evaluate the quantized model. |
| `chain_tqeb` | Train → evaluate FP32 → quantize → evaluate the quantized model → benchmark. |
| `chain_eqe` | Evaluate FP32 → quantize → evaluate the quantized model. |
| `chain_eqeb` | Evaluate FP32 → quantize → evaluate the quantized model → benchmark. |
| `chain_qb` | Quantize → benchmark. |

Only `quantization.operating_mode: default` is supported. There is no TensorFlow training, QAT, mixed-precision search, calibration dataset search, or standalone gaze `deployment`/`chain_qd` workflow. Board model validation and benchmarking do not create or flash an application.

## Models and data

The four registered architectures are `mobilenetv2_w035_pt`, `st_resnetmicro_actrelu_pt`, `st_resnetnano_actrelu_pt`, and `st_resnettiny_actrelu_pt`. Examples use normalized float32 RGB inputs `(N, 3, 224, 224)` and outputs `(N, 2)` ordered `[pitch, yaw]`. QDQ ONNX artifacts keep float32 external inputs and outputs.

The `ethxgaze` loader supports labeled training/validation, official within-dataset test references, and indexed person-specific test references. Selecting person-specific references does not adapt the model, and the evaluator reports pooled sample metrics, not official person-specific macro scores. Your own data must follow the same HDF5 contract; no automatic split or generic converter is provided.

## Task-oriented tutorials

- [Define and train your own gaze model](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/tutorials/how_to_define_and_train_my_own_model_ge.md)
- [Fine-tune a gaze model on your own dataset](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/tutorials/how_to_finetune_a_model_zoo_model_on_my_own_dataset_ge.md)
- [Compare FP32 and INT8 angular error](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/tutorials/how_to_compare_the_accuracy_after_quantization_of_my_model_ge.md)

## Service guides

Read the [source guides](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/docs/gaze_estimation_docs) on GitHub, or use the following navigation in the published documentation.

```{toctree}
:maxdepth: 1

Training (PyTorch) <gaze_estimation/training_torch>
Evaluation <gaze_estimation/evaluation>
Quantization <gaze_estimation/quantization>
Prediction <gaze_estimation/prediction>
Benchmarking <gaze_estimation/benchmarking>
Models <gaze_estimation/models>
Datasets <gaze_estimation/datasets>
```