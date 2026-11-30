# Human Activity Recognition deployment

Human Activity Recognition uses a use-case-specific STM32U5 application. This guide covers deploying a Human Activity Recognition (HAR) Keras model to the supported B-U585I-IOT02A application using ST Edge AI.

## 1. Before you start

The provided application supports the [B-U585I-IOT02A](https://www.st.com/en/evaluation-tools/b-u585i-iot02a.html) board with the ISM330DHCX accelerometer. Install [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) and either use the [ST Edge AI Model Bench](https://edgeai.st.com/model-bench/) or install [ST Edge AI Core](https://www.st.com/en/development-tools/stedgeai-core.html).

## 2. Configure deployment

Start from the HAR [`deployment_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/human_activity_recognition/config_file_examples/deployment_config.yaml). Use the model's original class order and preprocessing settings:

```yaml
operation_mode: deployment

model:
  model_path: /path/to/har_model.keras

dataset:
  class_names: [Stationary, Walking, Jogging, Biking]

preprocessing:
  gravity_rot_sup: true
  normalization: false

tools:
  stedgeai:
    optimization: balanced
    on_cloud: true

deployment:
  c_project_path: ../application_code/sensing/STM32U5/
  IDE: GCC
  verbosity: 1
  hardware_setup:
    serie: STM32U5
    board: B-U585I-IOT02A
```

For local generation, set `on_cloud: false` and provide the path to the ST Edge AI executable. Copy the `preprocessing` section from the model's training configuration; mismatched preprocessing or class order can produce incorrect predictions.

## 3. Build, flash, and view output

Connect the B-U585I-IOT02A, then run from `human_activity_recognition/`:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name deployment_config.yaml
```

The service generates and builds the application and flashes the board. Open a serial terminal to view inference results. The window length determines the prediction interval: the application samples the accelerometer at about 26 Hz, so the supplied 24-step model predicts approximately once per second.
