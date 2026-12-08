# Depth Estimation STM32 model zoo

Depth Estimation predicts relative scene depth from a single image, enabling applications such as obstacle avoidance, 3D scene reconstruction, and augmented reality on STM32 devices. This use case is implemented with TensorFlow tooling.

## Operation modes

The `operation_mode` attribute selects the service to run. This use case currently implements prediction and benchmarking.

| operation_mode attribute | Operations                                                                                                                                           |
|:---------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------|
| `prediction`   | Generate depth-map visualizations from images                                                                               |
| `benchmarking` | Measure model memory footprints and inference performance for a supported STM32 target                                                              |

The currently supported `model_type` is `fast_depth`. Prediction supports TFLite and ONNX models; use the checked-in configurations as starting points.


Minimal example YAML files for prediction and benchmarking are available in [config_file_examples](./config_file_examples/). The [STM32 model zoo](https://github.com/STMicroelectronics/stm32ai-modelzoo/) also provides pretrained models and their configuration files.

```{toctree}
:maxdepth: 1
Models <../docs/depth_estimation_docs/models>
Benchmarking <../docs/depth_estimation_docs/benchmarking>
Prediction <../docs/depth_estimation_docs/prediction>

```
