# Human Activity Recognition STM32 model zoo

Human Activity Recognition (HAR) classifies physical activities, such as walking, jogging, or sitting, from 3-axis accelerometer data. It enables smart wearable and IoT applications on STM32 devices.

This page takes you from a dataset to a trained and evaluated model with as few configuration changes as possible. Every service is selected with the `operation_mode` attribute of a YAML file and launched with the same command.

## Before you start

1. Set up your Python environment as described in [Getting started](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/getting_started.md).
2. Run all commands from the `human_activity_recognition/` folder:

   ```bash
   cd stm32ai-modelzoo-services/human_activity_recognition
   ```

3. Pretrained models are loaded by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models). For example:

   ```yaml
   model:
     model_name: st_ign
     input_shape: (24, 3, 1)
     pretrained_dataset_name: mobility_v1
     model_precision: float32
   ```

### Use case at a glance

| | |
|:--|:--|
| Example configurations | [config_file_examples/](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/human_activity_recognition/config_file_examples) |
| Full user configuration | [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/human_activity_recognition/user_config.yaml) |
| Framework | TensorFlow |
| Model names | `st_ign`, `st_gmp` |
| `model.input_shape` | `(window_length, 3, 1)`, e.g. `(24, 3, 1)` or `(48, 3, 1)` |
| Input preprocessing | `preprocessing.gravity_rot_sup` and `preprocessing.normalization` |
| Datasets | `wisdm` and `mobility_v1` |
| Trained model | `.keras` (float) |
| Target board | B-U585I-IOT02A |

The available models, their accuracy, and their footprints are listed in the [Models guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/human_activity_recognition_docs/models.md).

### How a run works

```bash
python stm32ai_main.py --config-path <config-folder> --config-name <config-file>.yaml
```

- Without `--config-path` and `--config-name`, `user_config.yaml` is used.
- Each run creates `experiments_outputs/<date_time>/`, which contains the log `stm32ai_main.log` and trained models in `saved_models/`.
- Any YAML value can be overridden on the command line, for example `training.epochs=2` or `operation_mode=evaluation`.
- Relative paths for datasets and models are resolved from the `human_activity_recognition/` folder; absolute paths also work.

## Prepare your dataset

Two datasets are supported. `class_names` must be set exactly as shown, in the same order.

| `dataset_name` | Files | `class_names` |
|:--|:--|:--|
| `wisdm` | `training_path`: the `WISDM_ar_v1.1_raw.txt` file from the [WISDM dataset](https://www.cis.fordham.edu/wisdm/dataset.php) | `[Jogging, Stationary, Stairs, Walking]` |
| `mobility_v1` | `training_path` and `test_path`: the `train.pkl` and `test.pkl` splits | `[Stationary, Walking, Jogging, Biking]` |

A small `mobility_v1` sample for testing the workflow is provided in [datasets/mobility_v1/](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/human_activity_recognition/datasets/mobility_v1).

If `test_path` is empty, `test_split` (`0.25` in the examples) of `training_path` is used for testing. `validation_split` (default `0.2`) of the remaining data is used for validation. See the [Datasets guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/human_activity_recognition_docs/datasets.md).

## 1. Train a model

Edit these keys in [config_file_examples/training_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/human_activity_recognition/config_file_examples/training_config.yaml):

```yaml
model:
  model_name: st_ign                        # or st_gmp
  input_shape: (24, 3, 1)                   # the first dimension is the window length

dataset:
  dataset_name: wisdm
  class_names: [Jogging, Stationary, Stairs, Walking]
  training_path: /path/to/WISDM_ar_v1.1/WISDM_ar_v1.1_raw.txt
  validation_split: 0.2
  test_split: 0.25

preprocessing:
  gravity_rot_sup: True                     # gravity rotation and suppression
  normalization: False
```

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```

The trained model is saved as `experiments_outputs/<date_time>/saved_models/best_model.keras`. The example runs only 2 epochs; increase `training.epochs` for a real training.

Optimizer, callbacks, dropout, and resuming a training are described in the [Training guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/human_activity_recognition_docs/training.md).

## 2. Evaluate a model

[config_file_examples/evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/human_activity_recognition/config_file_examples/evaluation_config.yaml) evaluates the pretrained `st_ign` WISDM model. Set `dataset.training_path` to your WISDM file and run it.

To evaluate your own model, replace the `model` section, because `model_name` and `model_path` cannot be used together. Keep `dataset` and `preprocessing` identical to the ones used for training.

```yaml
model:
  model_path: /path/to/experiments_outputs/<date_time>/saved_models/best_model.keras
```

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name evaluation_config.yaml
```

Accuracy and the confusion matrix are written to `experiments_outputs/<date_time>/`. See the [Evaluation guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/human_activity_recognition_docs/evaluation.md).

## 3. Run several steps at once

Chained services run consecutive steps with a single configuration file. `chain_tb` trains a model, then benchmarks it:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tb_config.yaml
```

Benchmarking, `chain_tb`, and deployment also need the `tools` section: set `tools.stedgeai.on_cloud` to use the [ST Edge AI Model Bench](https://edgeai.st.com/model-bench/), or `tools.stedgeai.path_to_stedgeai` and `tools.path_to_cubeIDE` for local tools. Deployment uses STM32CubeIDE to build and flash the application on the B-U585I-IOT02A board.

## Operation modes

The `operation_mode` attribute defines the service you want to run. In the names of chained modes, `t` = training, `b` = benchmarking.

| operation_mode attribute | Operations |
|:-------------------------|:-----------|
| `training`               | Train an HAR model |
| `evaluation`             | Evaluate the accuracy of a float model on a test or validation dataset |
| `benchmarking`           | Benchmark a float model on an STM32 board |
| `deployment`             | Deploy a model on an STM32 board |
| `chain_tb`               | Sequentially: training, benchmarking of trained model |

See the [Benchmarking](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/human_activity_recognition_docs/benchmarking.md) and [Deployment](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/human_activity_recognition_docs/deployment.md) guides for the other services.

```{toctree}
:maxdepth: 1

Models <human_activity_recognition/models>
Datasets <human_activity_recognition/datasets>
Training <human_activity_recognition/training>
Evaluation <human_activity_recognition/evaluation>
Benchmarking <human_activity_recognition/benchmarking>
Deployment <human_activity_recognition/deployment>
```
