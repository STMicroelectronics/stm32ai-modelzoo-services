# Time Series Regression STM32 model zoo

Time Series Regression (TSR) predicts continuous values from sequences of sensor or signal data. The workflow trains tsai/PyTorch models and exports ONNX models for evaluation, quantization, and benchmarking.

## Before you start

1. Set up the Python environment described in [Getting started](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/getting_started.md).
2. Run the commands below from the `time_series_regression` directory:

   ```bash
   cd time_series_regression
   ```

3. Start with the [example configurations](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/time_series_regression/config_file_examples) or the full [user configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/user_config.yaml).
4. Pretrained models are loaded by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models). For example:

   ```yaml
   model:
     model_name: inceptiontime
     input_shape: [1, 50, 32]
     pretrained_dataset_name: electric_motor_temperature
     model_precision: w8a16_ptq_qmn
   ```

   To use your own model file instead, replace these four attributes with `model_path: <path-to-your-model>`. `model_name` and `model_path` are mutually exclusive.

### How a run works

Select a service with `operation_mode` and run:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name <config-file>.yaml
```

Without these options, the script uses `user_config.yaml`. Hydra creates an experiment directory under `experiments_outputs/<timestamp>/` by default, containing the resolved configuration, `stm32ai_main.log`, and the applicable model and result artifacts. Configuration values can also be overridden on the command line.

## Prepare your dataset

Choose a supported Monash dataset, NPZ files, single-file CSV splits, or DatasetFactory session folders. For NPZ files, the feature array has shape `(n_samples, n_channels, seq_len)` and the target array has shape `(n_samples,)` or `(n_samples, n_targets)`. Keep sessions or other related recordings in separate splits to prevent data leakage.

See the [dataset guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_regression_docs/datasets.md) and the [dataset preparation tutorial](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/tutorials/how_to_prepare_my_own_tsr_dataset.md) for supported formats and a complete NPZ example.

## 1. Train a model

The [training example](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/config_file_examples/training_config.yaml) uses the Monash `floodmodeling1` dataset, downloaded on first use, and trains `XCM` for two epochs. Change the dataset, model, and training settings for your experiment:

```yaml
model:
  model_name: XCM
  arch_params:
    nf: 128

dataset:
  dataset_name: floodmodeling1
```

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```

The run exports a trainable tsai `.pkl` learner and an `.onnx` model in `saved_models/`. For custom data and additional settings, see the [training guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_regression_docs/training.md).

## 2. Evaluate a model

Start from [evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/config_file_examples/evaluation_config.yaml). Its reference model uses Electric Motor Temperature NPZ files; prepare those files or replace the dataset and model with your own. To use a local model, replace the `model` section with `model_path: /path/to/model.onnx` or a trainable `.pkl` learner.

Keep the preprocessing and training data used to calculate standardization statistics consistent with training.

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name evaluation_config.yaml
```

MAE, RMSE, and R² are logged in the experiment output. The [evaluation guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_regression_docs/evaluation.md) also describes evaluation on a supported STM32N6 target.

## 3. Quantize a model

Start from [quantization_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/config_file_examples/quantization_config.yaml), select a float ONNX model, and provide representative calibration data. When standardization is enabled, provide the original training data to recompute its statistics.

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name quantization_config.yaml
```

The `Onnx_quantizer` writes a quantized ONNX model under the run's `quantized_models/` directory. Compare it with the float model using the [quantization-accuracy tutorial](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/tutorials/how_to_compare_the_accuracy_after_quantization_of_my_model_tsr.md).

## 4. Run several steps at once

Chained modes pass the model between consecutive services. For example, after preparing the dataset referenced by its configuration, `chain_tqe` trains, quantizes, and evaluates:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tqe_config.yaml
```

Use an example configuration for the chosen chain and configure every included service. `chain_eqe` compares a float model with its quantized version; `chain_qb` quantizes and benchmarks.

## Operation modes

In chained mode names, `t` = training, `e` = evaluation, `q` = quantization, and `b` = benchmarking.

| `operation_mode` | Operations |
|:--|:--|
| `training` | Train a model |
| `evaluation` | Evaluate a float or quantized model |
| `quantization` | Quantize a float ONNX model |
| `benchmarking` | Measure model footprints and, where available, target performance |
| `prediction` | Predict values for new sequences |
| `chain_tb` | Train and benchmark |
| `chain_tbqeb` | Train, benchmark, quantize, evaluate, and benchmark |
| `chain_tqe` | Train, quantize, and evaluate |
| `chain_eqe` | Evaluate float, quantize, and evaluate quantized |
| `chain_qb` | Quantize and benchmark |
| `chain_eqeb` | Evaluate float, quantize, evaluate quantized, and benchmark |

See the [benchmarking](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_regression_docs/benchmarking.md) and [prediction](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_regression_docs/prediction.md) guides for the remaining standalone services. This use case does not implement a `deployment` operation mode; benchmarking and on-target evaluation are not automated application deployment.

```{toctree}
:maxdepth: 1

Models <time_series_regression/models>
Training <time_series_regression/training>
Evaluation <time_series_regression/evaluation>
Quantization <time_series_regression/quantization>
Benchmarking <time_series_regression/benchmarking>
Prediction <time_series_regression/prediction>
Datasets <time_series_regression/datasets>
```
