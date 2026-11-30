# STM32H7 deployment

This guide covers deployment for Image Classification and Object Detection.

This guide describes how to deploy a pre-trained model on STM32H7 targets. Supported model formats and toolchains depend on the target platform:

| Target | Model formats | Toolchain |
|---|---|---|
| STM32H7 | `.tflite`, `.h5`, `.onnx` | STM32Cube.AI + STM32CubeIDE |

## 1. Before You Start

### 1.1 Hardware Setup

The [STM32H7 application code](https://github.com/STMicroelectronics/STM32H7-GettingStarted-ImageClassification/blob/main/README.md) runs on:

- [STM32H747I-DISCO](https://www.st.com/en/product/stm32h747i-disco) + [B-CAMS-OMV](https://www.st.com/en/product/b-cams-omv) camera module

The Object Detection application code also runs on the same board and camera module: [STM32H7 Object Detection application code](https://github.com/STMicroelectronics/STM32H7-GettingStarted-ObjectDetection/blob/main/README.md).

### 1.2 Software Requirements

1. [STM32Cube.AI](https://www.st.com/en/embedded-software/x-cube-ai.html) — to generate optimized C code from a tflite/h5/onnx model. Available via the [ST Edge AI Model Bench](https://edgeai.st.com/model-bench) (no local install needed) or locally.
2. [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) — to build the embedded project.

**Constraints:** Only 8-bit quantized TFLite models are supported (`quantize: True` if the model is not already quantized). `quantization_input_type`: int8 or uint8. `quantization_output_type`: float.

## 2. YAML Configuration

The deployment is driven by a YAML configuration file. Use the configuration supplied by the application and set `operation_mode` to `deployment`.

### 2.1 Model and Operation Mode

Set `operation_mode` to `deployment` to run the deployment workflow. In the `model` section, either select a pretrained model by name and provide its metadata, or provide a path to a model file. The fields available depend on the use case and model:

```yaml
operation_mode: deployment

model:
  model_name: <model-name>
  input_shape: (<height>, <width>, <channels>)
  pretrained: True
  pretrained_dataset_name: <pretrained-dataset>
  model_precision: <precision>
```

Alternatively, provide `model_path` pointing to a supported model file instead of selecting a model by name. Supported formats include `.tflite`, `.h5`, and `.onnx`. For Object Detection, `model_type` is also required to identify the model architecture.

### 2.2 Dataset Configuration

In the `dataset` section, `class_names` lists the labels associated with the model outputs. Provide the names in the order expected by the model.

```yaml
dataset:
  name: <dataset-name>
  class_names: [<class-name-1>, <class-name-2>]
```

For a large set of labels, use `classes_file_path` to point to a text file with one class name per line.

### 2.3 Preprocessing Configuration

Preprocessing must match the model’s training settings and the H7 application’s supported options. A typical image-input configuration is:

```yaml
preprocessing:
  resizing:
    interpolation: bilinear
    aspect_ratio: fit
  color_mode: rgb
```

Supported `aspect_ratio` values include `fit`, `crop`, and `padding`. Supported color modes include `rgb`, `bgr`, and, for some applications, `grayscale`. Check the corresponding use-case configuration for exact support. The H7 C application uses `nearest` interpolation regardless of the `interpolation` value in this configuration.

### 2.4 Post-Processing Configuration

Post-processing is model- and use-case-specific. Image classification does not require post-processing. Object detection configurations may include fields such as confidence and non-maximum suppression thresholds:

```yaml
postprocessing:
  confidence_thresh: 0.5
  NMS_thresh: 0.5
  IoU_eval_thresh: 0.5
  max_detection_boxes: 10
```

Use the application’s example configuration for required post-processing fields and valid values.

### 2.5 Tools and Deployment Parameters

The `tools` and `deployment` sections configure the toolchain and target board:

```yaml
tools:
  stedgeai:
    optimization: balanced
    on_cloud: True
    path_to_stedgeai: C:/ST/STEdgeAI/<x.y>/Utilities/windows/stedgeai.exe
  path_to_cubeIDE: C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE/stm32cubeide.exe

deployment:
  c_project_path: ../application_code/<use_case>/STM32H7/
  IDE: GCC
  verbosity: 1
  hardware_setup:
    serie: STM32H7
    board: STM32H747I-DISCO
    input: CAMERA_INTERFACE_DCMI
    output: DISPLAY_INTERFACE_USB
```

- `optimization`: `"balanced"`, `"time"`, or `"ram"`.
- `on_cloud`: set to `True` to use ST Edge AI Model Bench, `False` to use a local STEdgeAI installation.
- `board`: `STM32H747I-DISCO` or `NUCLEO-H743ZI2` where supported by the application.
- `input` (Nucleo only): `CAMERA_INTERFACE_DCMI`, `CAMERA_INTERFACE_USB`, or `CAMERA_INTERFACE_SPI`.
- `output` (Nucleo only): `DISPLAY_INTERFACE_USB` or `DISPLAY_INTERFACE_SPI`.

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

Connect the camera board to the STM32H747I-DISCO board using a flat flex cable, then connect the board to your computer via USB cable.

![plot](../img/ic_hardware_setup.JPG)

Launch deployment from the use-case root with its H7 deployment configuration:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name <deployment-config.yaml>
```

Or, if you configured `user_config.yaml` directly:

```bash
python stm32ai_main.py
```

To quantize a Keras model and deploy it in one step, use the `chain_qd` tool and the use-case-specific chain configuration:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name <chain-qd-config.yaml>
```

The generated application and deployment logs are saved under the experiment output directory specified by the Hydra configuration. 
