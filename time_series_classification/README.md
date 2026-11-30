# Time Series Classification STM32 model zoo

Time Series Classification predicts a class from sequential sensor or signal data, such as appliance power consumption or motion sensor recordings, on STM32 devices. The service is built on [tsai](https://github.com/timeseriesAI/tsai) (fastai and PyTorch) and exports models to ONNX for embedded deployment.

This page takes you from a dataset to a trained, quantized, and evaluated model with as few configuration changes as possible. Every service is selected with the `operation_mode` attribute of a YAML file and launched with the same command.

## Before you start

1. Set up your Python environment as described in [Getting started](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/getting_started.md).
2. Run all commands from the `time_series_classification/` folder:

   ```bash
   cd stm32ai-modelzoo-services/time_series_classification
   ```

3. Pretrained models are loaded by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models). For example:

   ```yaml
   model:
     model_name: inceptiontime16
     input_shape: [1, 1, 720]
     pretrained_dataset_name: custom_home_devices
     model_precision: w8a16_ptq_qmn
   ```

### Use case at a glance

| | |
|:--|:--|
| Example configurations | [config_file_examples/](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/time_series_classification/config_file_examples) |
| Full user configuration | [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/user_config.yaml) |
| Framework | PyTorch (tsai) |
| Model names | tsai architectures registered in [models.py](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/tsai_adapter/src/models/models.py), e.g. `inceptiontime`, `rescnn`, `fcnplus` |
| `model.input_shape` | `[1, channels, sequence_length]`, e.g. `[1, 1, 720]` |
| Input preprocessing | `preprocessing.standardization`, optional FFT and windowing |
| Dataset formats | UCR/UEA archive datasets by name, NPZ files, and CSV files |
| Trained model | `.pkl` tsai learner and `.onnx` export |
| Default quantized model | QDQ `.onnx` (`Onnx_quantizer`) |

The available models are listed in the [Models guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_classification_docs/models.md).

### How a run works

```bash
python stm32ai_main.py --config-path <config-folder> --config-name <config-file>.yaml
```

- Without `--config-path` and `--config-name`, `user_config.yaml` is used.
- Each run creates `experiments_outputs/<date_time>/`, which contains the log `stm32ai_main.log`, trained models in `saved_models/`, and quantized models in `quantized_models/`.
- Any YAML value can be overridden on the command line, for example `training.epochs=2` or `operation_mode=evaluation`.
- Relative paths for datasets and models are resolved from the `time_series_classification/` folder; absolute paths also work.

## Prepare your dataset

Data is a batch of samples shaped `(N, C, L)`: `N` samples, `C` channels, and `L` time steps. Three sources are supported:

- **UCR/UEA archive:** set `dataset.dataset_name` to the archive name, for example `NATOPS`. The dataset is downloaded when it is missing.
- **NPZ:** one file per split, with an `X` array shaped `(N, C, L)` or `(N, L)`, and a `y` array with one label per sample.
- **CSV:** one sample per row, with flattened features and the label in the last column.

Set `dataset.class_names` in the order of the model outputs, and use the same order for every service. If `validation_path` is empty, `validation_split` (default `0.2`) of `training_path` is used for validation. If `test_path` is empty, `test_split` (default `0.2`) of the remaining training data is used for testing.

The examples use the six-class Home Devices dataset. Generate it once with the command below; it writes `train.npz`, `test.npz`, and `class_names.json` to `datasets/custom_home_devices/`, the paths used by the example configurations:

```bash
python datasets/custom_home_devices/generate_custom_home_devices.py
```

The CSV layout, the NATOPS labels, and the Home Devices sources are described in the [Datasets guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_classification_docs/datasets.md).

## 1. Train a model

Edit these keys in [config_file_examples/training_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/training_config.yaml):

```yaml
model:
  model_name: inceptiontime
  input_shape: [1, 1, 720]

dataset:
  dataset_name: custom_home_devices
  training_path: /path/to/custom_home_devices/train.npz
  test_path: /path/to/custom_home_devices/test.npz
  class_names: [Kettle, Toaster, Washing Machine, Tumbler, Dishwasher, Fridge/Freezer]
  validation_split: 0.2

preprocessing:
  standardization: true                     # statistics computed on the training data
```

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```

The trained model is saved in `experiments_outputs/<date_time>/saved_models/` as `<model_name>_<dataset_name>_<input_shape>_float32.onnx`, for example `inceptiontime_custom_home_devices_1x1x720_float32.onnx`. A matching `.pkl` learner can be used to resume training. The example trains for up to 50 epochs with early stopping; add `training.epochs=2` to the command for a quick check.

Losses, optimizers, architecture overrides, and windowing are described in the [Training guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_classification_docs/training.md).

## 2. Evaluate a model

[config_file_examples/evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/evaluation_config.yaml) evaluates the pretrained, quantized `inceptiontime16` Home Devices model. Set the dataset paths and run it.

To evaluate your own model, replace the `model` section, because `model_name` and `model_path` cannot be used together. Keep `dataset` and `preprocessing` identical to the ones used for training: with `standardization: true`, `training_path` is needed to recompute the statistics.

```yaml
model:
  model_path: /path/to/experiments_outputs/<date_time>/saved_models/<model>.onnx   # float or quantized
```

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name evaluation_config.yaml
```

Accuracy and the confusion matrix are written to `experiments_outputs/<date_time>/`. To run a quantized model on the STM32N6 board instead of the host, use [config_file_examples/evaluation_n6_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/evaluation_n6_config.yaml); see the [Evaluation guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_classification_docs/evaluation.md).

## 3. Quantize a model

Quantization needs calibration samples that are representative of your data and preprocessed the same way as for training.

In [config_file_examples/quantization_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/quantization_config.yaml), set the dataset paths. Calibration samples are read from `dataset.quantization_path` if set; otherwise, the training data is used. To quantize your own model, replace `model_name` and `pretrained_dataset_name` with `model_path`, and keep `input_shape`, which is used to name the quantized model:

```yaml
model:
  model_path: /path/to/experiments_outputs/<date_time>/saved_models/<model>_float32.onnx
  input_shape: [1, 1, 720]
```

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name quantization_config.yaml
```

The `Onnx_quantizer` saves a QDQ `.onnx` model to `experiments_outputs/<date_time>/quantized_models/`. Weight and activation types, AdaQuant, and Qmn are described in the [Quantization guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_classification_docs/quantization.md).

## 4. Run several steps at once

Chained services run consecutive steps with a single configuration file. For example, `chain_tqe` trains, quantizes, and evaluates a model:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tqe_config.yaml
```

`chain_eqe` evaluates a float model, quantizes it, and evaluates the quantized model, so you can compare their accuracy in one run. Chains that start with evaluation or quantization need an existing model, set with `model_name` or `model_path`. Each chain has a matching example in [config_file_examples/](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/time_series_classification/config_file_examples).

Benchmarking and the chains that include it (`chain_tb`, `chain_tbqeb`, `chain_qb`, `chain_eqeb`) also need the `tools` section: set `tools.stedgeai.on_cloud` to use the [ST Edge AI Model Bench](https://edgeai.st.com/model-bench/), or `tools.stedgeai.path_to_stedgeai` and `tools.path_to_cubeIDE` for local tools. See the [Benchmarking guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_classification_docs/benchmarking.md).

## Operation modes

The `operation_mode` attribute defines the service you want to run. In the names of chained modes, `t` = training, `e` = evaluation, `q` = quantization, `b` = benchmarking.

| operation_mode attribute | Operations |
|:-------------------------|:-----------|
| `training`               | Train a model from the tsai architectures in the model zoo or continue training a `.pkl` learner |
| `evaluation`             | Evaluate the accuracy of a float or quantized model on a test or validation dataset |
| `quantization`           | Quantize a float model |
| `prediction`             | Predict the classes of labelled or unlabelled samples using a float or quantized model |
| `benchmarking`           | Benchmark a float or quantized model on an STM32 board |
| `chain_tb`               | Sequentially: training, benchmarking of trained model |
| `chain_tbqeb`            | Sequentially: training, benchmarking of trained model, quantization, evaluation of quantized model, benchmarking of quantized model |
| `chain_tqe`              | Sequentially: training, quantization of trained model, evaluation of quantized model |
| `chain_eqe`              | Sequentially: evaluation of a float model, quantization, evaluation of the quantized model |
| `chain_qb`               | Sequentially: quantization of a float model, benchmarking of quantized model |
| `chain_eqeb`             | Sequentially: evaluation of a float model, quantization, evaluation of quantized model, benchmarking of quantized model |

See the [Benchmarking](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_classification_docs/benchmarking.md) and [Prediction](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_classification_docs/prediction.md) guides for the other services.

```{toctree}
:maxdepth: 1

Models <time_series_classification/models>
Datasets <time_series_classification/datasets>
Training <time_series_classification/training>
Evaluation <time_series_classification/evaluation>
Quantization <time_series_classification/quantization>
Benchmarking <time_series_classification/benchmarking>
Prediction <time_series_classification/prediction>
```
