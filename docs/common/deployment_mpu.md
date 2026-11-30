# STM32MPU deployment

This guide covers deployment for Image Classification, Object Detection, Pose Estimation, and Semantic Segmentation.

This guide describes how to deploy a pre-trained model on STM32MPU targets. Supported model formats and toolchains depend on the target platform:

| Target | Model formats | Toolchain |
|---|---|---|
| STM32MPU | `.tflite`, `.onnx` | X-LINUX-AI + ST Edge AI Model Bench |

## 1. Before You Start

### 1.1 Hardware Setup

The application-code READMEs document the following board and camera combinations:

- [STM32MP157F-DK2](https://www.st.com/en/evaluation-tools/stm32mp157f-dk2) + USB camera (Image Classification and Object Detection)
- [STM32MP135F-DK](https://www.st.com/en/evaluation-tools/stm32mp135f-dk) + [MB1897] GC2145 GalaxyCore camera module (Image Classification and Object Detection)
- [STM32MP257F-EV1](https://www.st.com/en/evaluation-tools/stm32mp257f-ev1) + [MB1864B] Sony IMX335 5Mpx camera module

The exact board support is application-specific. Refer to the application README for the supported hardware and connections:

- [Pose Estimation X-LINUX-AI application code](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/application_code/pose_estimation/STM32MP-LINUX/README.md)
- [Semantic Segmentation X-LINUX-AI application code](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/application_code/semantic_segmentation/STM32MP-LINUX/README.md)
- [Image Classification X-LINUX-AI application code](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/application_code/image_classification/STM32MP-LINUX/README.md)
- [Object Detection X-LINUX-AI application code](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/application_code/object_detection/STM32MP-LINUX/README.md)

### 1.2 Software Requirements

[X-LINUX-AI](https://www.st.com/en/embedded-software/x-linux-ai.html) expansion package for OpenSTLinux version `v6.1.0` is required by the current application-code READMEs. Follow the [installation wiki](https://wiki.st.com/stm32mpu/wiki/Category:X-LINUX-AI_expansion_package) to install it on the target board.

Model conversion is handled by [ST Edge AI Model Bench](https://edgeai.st.com/model-bench), so no local AI toolchain installation is needed. An internet connection and a free account are required.

## 2. YAML Configuration

The deployment is driven by a YAML configuration file. Use the configuration supplied by the application and set `operation_mode` to `deployment`.

### 2.1 Model and Operation Mode

Set `operation_mode` to `deployment`. In the model configuration, provide either a model name and its metadata or a path to a supported model file. 
```yaml
operation_mode: deployment

model:
  model_type: <model-architecture>  # Required for Object Detection, Pose Estimation, and Semantic Segmentation
  model_name: <model-name>
  input_shape: (<height>, <width>, <channels>)
  pretrained: True
  pretrained_dataset_name: <pretrained-dataset>
  model_precision: <precision>
  # Alternatively, where supported:
  # model_path: <path-to-tflite-or-onnx-model>
```

`model_type` identifies the model architecture and is required for Object Detection, Pose Estimation, and Semantic Segmentation. It is not required for Image Classification. Use the deployment example at `<use_case>/config_file_examples/deployment_mpu_config.yaml` for the exact fields and supported model types. On STM32MP2, a TFLite or ONNX model may be converted to NBG format for hardware acceleration; if NBG generation is unavailable, the original model can run on the CPU.

### 2.2 Dataset Configuration

In the `dataset` section, `class_names` provides the model's labels in the order expected by its outputs. For larger label sets, use `classes_file_path` to point to a text file containing one class name per line, where supported:

```yaml
dataset:
  name: <dataset-name>
  class_names: [<class-name-1>, <class-name-2>]
  # Alternatively, for larger label sets:
  # classes_file_path: <path-to-labels-file>
```

Some applications have additional dataset fields. For example, Pose Estimation can infer keypoint names from the model unless a `keypoints_file_path` is supplied. See `<use_case>/config_file_examples/deployment_mpu_config.yaml` for the corresponding use-case fields.

### 2.3 Preprocessing Configuration

Preprocessing must match the model's training settings and the application code's supported options. The current MPU applications support bilinear interpolation, `fit` aspect ratio, and `rgb` color mode:

```yaml
preprocessing:
  resizing:
    interpolation: bilinear
    aspect_ratio: fit
  color_mode: rgb
```

### 2.4 Post-Processing Configuration

Post-processing fields depend on the model and application. For Object Detection, configurations may include thresholds and a maximum number of detections:

```yaml
postprocessing:
  confidence_thresh: 0.5
  NMS_thresh: 0.5
  IoU_eval_thresh: 0.5
  max_detection_boxes: 10
```

Use `<use_case>/config_file_examples/deployment_mpu_config.yaml` to check the required fields and valid values. Image Classification and Semantic Segmentation do not require post-processing settings in their deployment examples.

### 2.5 Tools and Deployment Parameters

The `tools` and `deployment` sections configure the toolchain, application project, and target board:

```yaml
tools:
  stedgeai:
    optimization: balanced
    on_cloud: True
    path_to_stedgeai: C:/ST/STEdgeAI/<x.y>/Utilities/windows/stedgeai.exe
  path_to_cubeIDE: C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE/stm32cubeide.exe

deployment:
  c_project_path: ../../application_code/<use_case>/STM32MP-LINUX/
  board_deploy_path: /usr/local/<application>
  verbosity: 1
  hardware_setup:
    serie: STM32MP2    # or STM32MP1
    board: STM32MP257F-EV1
    ip_address: X.X.X.X
```

- `serie`: `STM32MP2` or `STM32MP1`. For MP2, the model is automatically converted to NBG format via ST Edge AI Model Bench.
- `board`: `STM32MP257F-EV1`, `STM32MP157F-DK2`, or `STM32MP135F-DK`.
- `ip_address`: IP address of the board — deployment is performed over SSH.
- `board_deploy_path`: deployment directory on the target board.

### 2.6 Hydra and MLflow Settings

These sections are required in the configuration file:

```yaml
hydra:
  run:
    dir: ./tf/src/experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}

mlflow:
  uri: ./tf/src/experiments_outputs/mlruns
```

Each run creates a uniquely named experiment directory based on the timestamp. MLflow tracking files are stored at the specified URI.

## 3. Deployment

Connect the camera (or USB camera) to the STM32MPU board, connect the board to your network via Ethernet or Wi-Fi, and retrieve the board IP using the netdata tool on the home screen.

Launch deployment from the use-case root with its MPU deployment configuration:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name <deployment_mpu_config.yaml>
```

Or, if you configured `user_config.yaml` directly:

```bash
python stm32ai_main.py
```

To quantize a Keras model and deploy it in one step, use the use-case-specific chained configuration:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name <chain-qd-config.yaml>
```


