# STM32N6 deployment

This guide covers deployment for Image Classification, Pose Estimation, Object Detection, Semantic Segmentation, Re-Identification, Neural Style Transfer, Instance Segmentation, and Face Detection.

This guide demonstrates how to deploy a pre-trained model on STM32N6 targets. Supported model formats and toolchains depend on the target platform:

| Target | Model formats | Toolchain |
|---|---|---|
| STM32N6 | `.tflite` (quantized), `.onnx` QDQ | STEdgeAI + STM32CubeIDE |

## 1. Before You Start

### 1.1 Hardware Setup

Application code and its setup instructions are available from the following repositories:

- [Image Classification](https://github.com/STMicroelectronics/STM32N6-GettingStarted-ImageClassification/blob/main/README.md)
- [Pose Estimation](https://github.com/STMicroelectronics/STM32N6-GettingStarted-PoseEstimation/blob/main/README.md)
- [Object Detection](https://github.com/STMicroelectronics/STM32N6-GettingStarted-ObjectDetection/blob/main/README.md)
- [Semantic Segmentation](https://github.com/STMicroelectronics/STM32N6-GettingStarted-SemanticSegmentation/blob/main/README.md)
- [Re-Identification](https://github.com/STMicroelectronics/STM32N6-GettingStarted-ReID/blob/main/README.md)
- [Instance Segmentation](https://github.com/STMicroelectronics/STM32N6-GettingStarted-InstanceSegmentation/blob/main/README.md)
- [Face Detection](https://github.com/STMicroelectronics/STM32N6-GettingStarted-FaceDetection/blob/main/README.md)

The application code supports the following boards:

- [STM32N6570-DK](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html) discovery board
- [NUCLEO-N657X0-Q](https://www.st.com/en/evaluation-tools/nucleo-n657x0-q.html) nucleo board

And one of the following camera modules (detected automatically — no configuration required):

- MB1854 IMX335 (provided with STM32N6570-DK)
- [STEVAL-55G1MBI](https://www.st.com/en/evaluation-tools/steval-55g1mbi.html)
- [STEVAL-66GYMAI1](https://www.st.com/en/evaluation-tools/steval-66gymai.html)

Optional display for the NUCLEO board: [X-NUCLEO-GFX01M2](https://www.st.com/en/evaluation-tools/x-nucleo-gfx01m2.html)

For applications delivered as submodules, initialize the corresponding application code from the repository root. For example:

```bash
git submodule update --init application_code/object_detection/STM32N6
```

### 1.2 Software Requirements

1. [STEdgeAI](https://www.st.com/en/development-tools/stedgeai-core.html) — to generate optimized C code from a tflite/onnx model.
2. [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) — to build the embedded project.

## 2. YAML Configuration

The deployment is driven by a YAML configuration file. Use the configuration supplied by the corresponding application and set `operation_mode` to `deployment`.

### 2.1 Model and Operation Mode

Select the model using the model fields supported by the use case. For a pretrained model, the configuration can identify its name, input shape, pretrained dataset, and precision:

```yaml
operation_mode: deployment

model:
   model_name: <model-name>
   input_shape: (<height>, <width>, <channels>)
   pretrained: True
   pretrained_dataset_name: <pretrained-dataset>
   model_precision: <precision>
```

The available model names, input shapes, and precision values are use-case-specific. Alternatively, `model_path` can point to a supported model file, such as a quantized TFLite (`.tflite`) or ONNX QDQ (`.onnx`) model. Follow the corresponding use-case guide for supported model formats and model-specific options.

### 2.2 Dataset Configuration

Dataset fields depend on the use case. When required by the workflow, specify the dataset name and paths to the class labels, evaluation data, and quantization data:

```yaml
dataset:
   dataset_name: <dataset-name>
   classes_file_path: <path-to-labels-file>
```

`classes_file_path` and data paths are only needed for workflows that use them. Set paths to match the local dataset layout; check the use-case configuration for required fields and supported dataset formats.

Some applications have other dataset fields required. For example, Pose Estimation can infer keypoint names from the model unless a `keypoints_file_path` is supplied. See `<use_case>/config_file_examples/` for the corresponding use-case fields.

### 2.3 Preprocessing Configuration

Preprocessing must match the settings used during training and be supported by the application code. A typical image-input configuration is:

```yaml
preprocessing:
   resizing:
      interpolation: bilinear
      aspect_ratio: fit
   color_mode: rgb
```

Supported interpolation, aspect-ratio handling, color modes, and any normalization or other preprocessing fields vary by use case and model. Use the corresponding deployment configuration as the reference; do not assume every option is supported by every application.

### 2.4 Tools and Deployment Parameters

The `tools` and `deployment` sections configure the toolchain and target board:

```yaml
tools:
  stedgeai:
    optimization: balanced
    on_cloud: True
    path_to_stedgeai: C:/ST/STEdgeAI/<x.y>/Utilities/windows/stedgeai.exe
  path_to_cubeIDE: C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE/stm32cubeide.exe

deployment:
  c_project_path: ../application_code/<use_case>/STM32N6/
  IDE: GCC
  verbosity: 1
  hardware_setup:
    serie: STM32N6
    board: STM32N6570-DK   # or NUCLEO-N657X0-Q
    output: "UVCL"          # NUCLEO-N657X0-Q only: "UVCL" or "SPI"
```

- `board`: `STM32N6570-DK` or `NUCLEO-N657X0-Q`.
- `output` (NUCLEO-N657X0-Q only): `"SPI"` for X-NUCLEO-GFX01M2, `"UVCL"` for USB/UVC host display.
- `c_project_path`: use the application project path specified in the relevant use-case guide. Some applications are provided as submodules; initialize the required submodule as documented for that application.

### 2.5 Hydra and MLflow Settings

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

The STM32N6 has no internal flash. To retain firmware after a reboot, it must be programmed in external flash. In **dev mode**, firmware is loaded directly into SRAM and will be lost on power-off.

### Boot Modes

| Mode | STM32N6570-DK | NUCLEO-N657X0-Q | Use |
|---|---|---|---|
| **Dev mode** | Both boot switches to the right | BOOT0 JP1 pos. 1, BOOT1 JP2 pos. 2 | Load from debug session / program external flash |
| **Boot from flash** | Both boot switches to the left | BOOT0 JP1 pos. 1, BOOT1 JP2 pos. 1 | Boot firmware from external flash |

Select your board:

<details>
<summary><b>STM32N6570-DK</b></summary>


1. Connect the CSI camera module with a flat cable.

  ![plot](../img/ic_STM32N6570-DK_Camera.JPG)

2. Connect the STLINK-V3EC USB-C port to your computer using a **USB-C to USB-C cable**.

   > **Warning:** A USB-A to USB-C cable may not work due to insufficient power delivery.

  ![plot](../img/ic_STM32N6570-DK_USB.JPG)

3. Set to **dev mode** and reconnect the power cable.

4. Launch deployment:

   ```bash
   python stm32ai_main.py --config-path ./config_file_examples/ --config-name deployment_n6_config.yaml
   ```

5. Once deployment is complete, set to **boot from flash** mode and reconnect the power cable.

6. When running, the LCD displays: camera stream, inference time, and confidence score of the detected class.

</details>

<details>
<summary><b>NUCLEO-N657X0-Q</b></summary>



1. Connect the CSI camera module with a flat cable.

  ![plot](../img/ic_NUCLEO-N657X0-Q.png)

2. Connect the STLINK-V3EC USB-C port to your computer using a **USB-C to USB-C cable**.

   > **Warning:** A USB-A to USB-C cable may not work due to insufficient power delivery.

3. Set to **dev mode** and reconnect the power cable.

4. Launch deployment:

   ```bash
   python stm32ai_main.py --config-path ./config_file_examples/ --config-name deployment_n6_config.yaml
   ```

5. Once deployment is complete, set to **boot from flash** mode and reconnect the power cable.

6. When running, the LCD displays: camera stream, inference time, and confidence score of the detected class.

</details>



To quantize a Keras model and deploy it in one step (applies to both boards):

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_qd_n6_config.yaml
```

> **Limitation:** The model `efficientnetv2s_384_fft_qdq_int8.onnx` is not currently supported.

</details>
