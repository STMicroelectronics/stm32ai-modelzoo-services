# Hand Posture deployment

Hand Posture uses a use-case-specific STM32F4 application. This guide covers deploying a Keras Hand Posture model to the supported NUCLEO-F401RE application using ST Edge AI and STM32CubeIDE.

## 1. Before you start

Required hardware:

- [NUCLEO-F401RE](https://www.st.com/en/evaluation-tools/nucleo-f401re.html)
- ST multi-zone ToF expansion board, such as [X-NUCLEO-53L8A1](https://www.st.com/en/ecosystems/x-nucleo-53l8a1.html)

Install [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) and either use the [ST Edge AI Model Bench](https://edgeai.st.com/model-bench/) or install [ST Edge AI Core](https://www.st.com/en/development-tools/stedgeai-core.html). The application and hardware setup are described in the [STM32F4 Hand Posture application guide](https://github.com/STMicroelectronics/STM32F4-GettingStarted-HandPosture/blob/main/README.md).

## 2. Configure deployment

Use the Hand Posture [`deployment_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/hand_posture/config_file_examples/deployment_config.yaml) as a starting point. Set the model, class order, preprocessing, tools, and deployment target:

```yaml
operation_mode: deployment

model:
  model_name: st_cnn2d_handposture
  input_shape: (8, 8, 2)
  pretrained_dataset_name: st_vl53l8cx_8classes   # or st_vl53l5cx_8classes
  model_precision: float32

dataset:
  class_names: [None, Like, Dislike, FlatHand, Fist, Love, BreakTime, CrossHands]

preprocessing:
  Max_distance: 400
  Min_distance: 100
  Background_distance: 120

tools:
  stedgeai:
    optimization: balanced
    on_cloud: true
  path_to_cubeIDE: C:/ST/STM32CubeIDE_<version>/STM32CubeIDE/stm32cubeide.exe

deployment:
  c_project_path: ../application_code/hand_posture/STM32F4/
  IDE: GCC
  verbosity: 1
  hardware_setup:
    serie: STM32F4
    board: NUCLEO-F401RE
```

Set `pretrained_dataset_name` to match the ToF sensor on your board: `st_vl53l8cx_8classes` for the VL53L8CX or `st_vl53l5cx_8classes` for the VL53L5CX.

To deploy your own trained model instead, set `model_path` and remove or comment out `model_name`, `input_shape`, `pretrained_dataset_name`, and `model_precision`:

```yaml
model:
  # model_name: st_cnn2d_handposture
  # input_shape: (8, 8, 2)
  # pretrained_dataset_name: st_vl53l8cx_8classes
  # model_precision: float32
  model_path: ./experiments_outputs/<date_time>/saved_models/best_model.keras
```

The preprocessing and class order must match the model used during training. For local generation, set `on_cloud: false` and specify `path_to_stedgeai`.

## 3. Build and flash

Connect the ToF board and NUCLEO-F401RE, then run this command from `hand_posture/`:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name deployment_config.yaml
```

The generated application can be exercised with the Gesture EVK GUI or a serial terminal. Follow the application guide for the sensor orientation and interface instructions.
