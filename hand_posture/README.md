# Hand Posture Recognition STM32 model zoo

Hand Posture Recognition classifies static hand gestures, such as like, dislike, or love sign, captured by ST multi-zone Time-of-Flight (ToF) sensors such as the [VL53L5CX](https://www.st.com/en/imaging-and-photonics-solutions/vl53l5cx.html) and [VL53L8CX](https://www.st.com/en/imaging-and-photonics-solutions/vl53l8cx.html). It enables touchless human-machine interaction on STM32 devices.

This page takes you from a dataset to a trained and evaluated model with as few configuration changes as possible. Every service is selected with the `operation_mode` attribute of a YAML file and launched with the same command.

## Before you start

1. Set up your Python environment as described in [Getting started](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/getting_started.md).
2. Run all commands from the `hand_posture/` folder:

   ```bash
   cd stm32ai-modelzoo-services/hand_posture
   ```

3. Pretrained models are loaded by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models). For example:

   ```yaml
   model:
     model_name: st_cnn2d_handposture
     input_shape: (8, 8, 2)
     pretrained_dataset_name: st_vl53l8cx_8classes
     model_precision : float32
   ```

### Use case at a glance

| | |
|:--|:--|
| Example configurations | [config_file_examples/](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/hand_posture/config_file_examples) |
| Full user configuration | [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/hand_posture/user_config.yaml) |
| Framework | TensorFlow |
| Model name | `st_cnn2d_handposture` |
| `model.input_shape` | `(8, 8, 2)`: an 8x8 zone frame with distance (`distance_mm`) and signal (`signal_per_spad`) channels |
| Input preprocessing | `preprocessing.Max_distance`, `Min_distance`, and `Background_distance` (mm) |
| Trained model | `.keras` (float) |
| Target board | NUCLEO-F401RE with a VL53L5CX or VL53L8CX expansion board |

The available models, their accuracy, and their footprints are listed in the [Models guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/hand_posture_docs/models.md).

### How a run works

```bash
python stm32ai_main.py --config-path <config-folder> --config-name <config-file>.yaml
```

- Without `--config-path` and `--config-name`, `user_config.yaml` is used.
- Each run creates `experiments_outputs/<date_time>/`, which contains the log `stm32ai_main.log` and trained models in `saved_models/`.
- Any YAML value can be overridden on the command line, for example `training.epochs=2` or `operation_mode=evaluation`.
- Relative paths for datasets and models are resolved from the `hand_posture/` folder; absolute paths also work.

## Prepare your dataset

Datasets are recorded with the [STSW-IMG035_EVK (Gesture EVK)](https://www.st.com/en/embedded-software/stsw-img035.html) datalogging tool. Put the recordings in one sub-folder per class. Folder names must match the class names.

```text
dataset_root/
   None/
      log__None__<session>/npz/data_*.npz
   Like/
   Dislike/
   ...
```

A sample 8-class VL53L8CX dataset is provided as [ST_VL53L8CX_handposture_dataset.zip](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/hand_posture/datasets/ST_VL53L8CX_handposture_dataset.zip). Unzip it into `hand_posture/datasets/` before running the examples. See the [Datasets guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/hand_posture_docs/datasets.md) to record your own data.

If `validation_path` is empty, `validation_split` (default `0.2`) of `training_path` is used for validation. If `test_path` is empty, the validation set is used for evaluation.

## 1. Train a model

Edit these keys in [config_file_examples/training_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/hand_posture/config_file_examples/training_config.yaml):

```yaml
model:
  model_name: st_cnn2d_handposture
  input_shape: (8, 8, 2)

dataset:
  dataset_name: st_vl53l8cx
  dataset_subsetname: 8classes
  class_names: [None, Like, Dislike, FlatHand, Fist, Love, BreakTime, CrossHands]
  training_path: /path/to/ST_VL53L8CX_handposture_dataset   # one sub-folder per class

preprocessing:
  Max_distance: 400                         # frames with the hand outside 100-400 mm are discarded
  Min_distance: 100
  Background_distance: 120                  # zones more than 120 mm behind the hand are removed
```

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```

The trained model is saved as `experiments_outputs/<date_time>/saved_models/best_model.keras`. The example runs only 2 epochs; increase `training.epochs` for a real training.

Data augmentation, callbacks, layer freezing, and resuming a training are described in the [Training guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/hand_posture_docs/training.md).

## 2. Evaluate a model

[config_file_examples/evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/hand_posture/config_file_examples/evaluation_config.yaml) evaluates the pretrained `st_cnn2d_handposture` VL53L8CX model. Set `dataset.test_path` to your test set and run it.

To evaluate your own model, replace the `model` section, because `model_name` and `model_path` cannot be used together. Keep `class_names` and `preprocessing` identical to the ones used for training.

```yaml
model:
  model_path: /path/to/experiments_outputs/<date_time>/saved_models/best_model.keras
```

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name evaluation_config.yaml
```

Accuracy and the confusion matrix are written to `experiments_outputs/<date_time>/`. See the [Evaluation guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/hand_posture_docs/evaluation.md).

## 3. Benchmark and deploy a model

Hand Posture models run in float on the NUCLEO-F401RE board, so no quantization step is needed.

- [config_file_examples/benchmarking_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/hand_posture/config_file_examples/benchmarking_config.yaml) measures the model footprints on the board.
- [config_file_examples/deployment_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/hand_posture/config_file_examples/deployment_config.yaml) builds and flashes the Hand Posture application.

Set the ST Edge AI Core (`tools.stedgeai.path_to_stedgeai`) and STM32CubeIDE (`tools.path_to_cubeIDE`) paths in the `tools` section. Deployment uses STM32CubeIDE to build and flash the application.

## Operation modes

The `operation_mode` attribute defines the service you want to run.

| operation_mode attribute | Operations |
|:-------------------------|:-----------|
| `training`               | Train a model from the model zoo or your own model |
| `evaluation`             | Evaluate the accuracy of a float model on a test or validation dataset |
| `benchmarking`           | Benchmark a float model on an STM32 board |
| `deployment`             | Deploy a model on an STM32 board |

See the [Benchmarking](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/hand_posture_docs/benchmarking.md) and [Deployment](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/hand_posture_docs/deployment.md) guides for the other services.

```{toctree}
:maxdepth: 1

Models <hand_posture/models>
Datasets <hand_posture/datasets>
Training <hand_posture/training>
Evaluation <hand_posture/evaluation>
Benchmarking <hand_posture/benchmarking>
Deployment <hand_posture/deployment>
```
