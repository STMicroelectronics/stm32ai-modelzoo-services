# Time Series Regression (TSR) STM32 model training

This document describes the reproducible training workflow for the Time Series Regression use case. The pipeline trains a tsai-based regression model, exports it to ONNX, and logs all metrics and artifacts.

## 1. Prepare the dataset

The TSR pipeline supports four dataset types:

**Monash datasets** (built-in, 15 available): specified by `dataset.dataset_name`. Datasets are listed in the [Monash Time Series Regression Archive](http://tseregression.org/). The dataset is downloaded automatically on first use and cached under the `dataset.dataset_path` directory (default: `./datasets`).

**External NPZ datasets**: specified by providing explicit `training_path`, `validation_path`, etc. Labeled training, validation, and test files contain two arrays:
- `X` of shape `(n_samples, n_channels, seq_len)`, dtype `float32`
- `y` of shape `(n_samples,)` for single-target or `(n_samples, n_targets)` for multi-target, dtype `float32`

Calibration and prediction NPZ files need `X`; their `y` array is optional.

**Single-file CSV splits**: use the `long` or `wide` layout with the corresponding column and window settings in the [dataset guide](datasets.md).

**DatasetFactory CSV exports**: set `training_path` (and other split paths) to a directory of recording-session sub-directories. Requires `sensors_to_use`, `target_name`, and `preprocessing.window_length`. See [Datasets documentation](datasets.md) for details.

See [Datasets documentation](datasets.md) for the full dataset guide.

Basic sanity checks:
- No NaN/Inf in features or targets (NaN rows are dropped automatically and logged).
- Consistent sequence length across all samples in a split.
- `float32` dtype — the pipeline casts automatically but it is best practice to provide the correct dtype.

---

## 2. Create your configuration file

### 2.1 Overview

Training is driven by a YAML configuration file. A ready-to-use [training configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/config_file_examples/training_config.yaml) is provided. The main sections are:

- `general` — project name, directory where to save models, seed, etc.
- `model` — model name or path, optional architecture parameters.
- `operation_mode` — set to `training` for this tutorial.
- `dataset` — dataset name or explicit NPZ file paths.
- `preprocessing` — FFT and standardization flags.
- `training` — batch size, epochs, optimizer, early stopping.
- `mlflow` — experiment tracking URI.
- `hydra` — output directory pattern.

### 2.2 General settings

```yaml
general:
  project_name: time_series_regression
  logs_dir: logs
  saved_models_dir: saved_models
  display_figures: True
  global_seed: 123
  gpu_memory_limit: 4
  deterministic_ops: True
```

- `project_name`: experiment name used to group runs in MLflow.
- `logs_dir`: output subdirectory for logs and metrics.
- `saved_models_dir`: output subdirectory for `.pkl` and `.onnx` exports.
- `display_figures`: whether to display scatter plots at end of run.
- `global_seed`: random seed for reproducibility.
- `gpu_memory_limit`: accepted for configuration compatibility; the TSR PyTorch initialization does not enforce a GPU memory limit.
- `deterministic_ops`: enable deterministic PyTorch ops when available.

### 2.3 Model section

```yaml
model:
  model_name: fcnplus        # architecture name (case-insensitive)
  # model_path: ./path/to/model.pkl  # uncomment to resume from checkpoint
  arch_params:               # optional architecture overrides
    layers: [128, 256, 128]  # filter counts per conv block
    kss: [7, 5, 3]           # kernel sizes — multi-scale temporal feature extraction
    fc_dropout: 0.1          # head dropout for regularisation
    residual: true           # skip connection — improves gradient flow
```

- `model_name`: name of a registered architecture (see §3.1 for the full list).
- `model_path`: path to a `.pkl` (resume training) or `.onnx` (evaluation/quantization). You have to select either `model_name` or `model_path`.
- `arch_params`: optional dictionary of architecture overrides (see §3.3).
- `input_shape`: not required for training — if omitted, it is automatically inferred from the training dataset's shape once loaded. Set it when fetching a pretrained model by `model_name`; a local ONNX model's input shape is detected from the file.

### 2.4 Dataset specification

**Monash dataset (simplest form):**

```yaml
dataset:
  dataset_name: FloodModeling1
  dataset_path: ./datasets    # cache root (default)
  seed: 123
```

**External NPZ dataset:**

```yaml
dataset:
  dataset_name: my_dataset
  training_path:   ./datasets/my_dataset/train.npz
  validation_path: ./datasets/my_dataset/val.npz
  test_path:       ./datasets/my_dataset/test.npz
  validation_split: 0.15   # used only when validation_path is absent
  test_split: 0.10         # used only when test_path is absent
  seed: 42
```

**DatasetFactory CSV exports:**

```yaml
dataset:
  dataset_name: my_sensor_recording
  training_path:   ./datasets/train_sessions/   # folder of session sub-directories
  validation_path: ./datasets/val_sessions/
  test_path:       ./datasets/test_sessions/
  sensors_to_use:
    - iis2mdc_mag        # CSV base-name (without .csv extension)
    - lps22hh_press
  target_name: lps22hh_temp   # CSV base-name of the target signal

preprocessing:
  window_length: 200     # required — windowing applied per session
  overlap: 0.5
  target_aggregation: mean
```

### 2.5 Preprocessing

```yaml
preprocessing:
  apply_fft: false       # convert to frequency magnitude spectrum
  standardization: true  # z-normalize using training statistics
```

- `standardization`: computed on the training split and applied to all splits. Recommended for stable training.
- `apply_fft`: applies `np.abs(np.fft.rfft(X, axis=-1))`, then keeps only `input_shape`'s last-dimension worth of frequency bins. During training, `input_shape` is auto-inferred if not set, so the full `rfft` output is kept in that case.

 **Critical:** Preprocessing must be identical in every service run (training, evaluation, quantization, prediction).

### 2.6 Training parameters

```yaml
training:
  batch_size: 32
  epochs: 200
  optimizer:
    Adam:
      learning_rate: 0.001
      weight_decay: 1.0e-4   # L2 regularisation — recommended for small datasets
  early_stopping:
    patience: 40             # stops when MAE does not improve for N epochs
```

- `batch_size`: number of samples per gradient step.
- `epochs`: maximum training epochs. With `early_stopping.patience=40` the run may stop well before the limit when the model converges.
- `optimizer`: specify `Adam`, `SGD`, `RMSProp` or `QHAdam`, with their parameters.
- `early_stopping.patience`: stops training when validation MAE stagnates.

The training loop uses fastai's `fit_one_cycle` which applies a built-in 1-cycle learning rate policy automatically.

### 2.7 Hydra and MLflow settings

```yaml
mlflow:
  uri: ./experiments_outputs/mlruns

hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

The example uses a time-stamped Hydra output directory. Configure distinct directories for concurrent runs or runs started within the same second.

---

## 3. Supported models

### 3.1 Model list

All model names are case-insensitive in the config file.

See the [models guide](models.md) for the registered names and pretrained-model availability.

### 3.2 Multi-target compatibility

For multi-target data, the pipeline pre-builds the model with the dataset's `c_out` dimension. Verify training, export, and target compatibility for the selected architecture.

### 3.3 Architecture parameters

Use `arch_params` to override any default architecture argument:

```yaml
model:
  model_name: inceptiontimeplus
  arch_params:
    nf: 64         # number of filters (default: 32)
    depth: 9       # number of inception blocks (default: 6)
    conv_dropout: 0.05
    sa: true       # add self-attention in the last block
```

For model-specific defaults, see [How to use tsai native models](../tutorials/how_to_use_native_models_tsr.md).

---

## 4. Train your model

To use [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/user_config.yaml), run from the TSR project root:

```bash
python stm32ai_main.py
```

To use a specific example config:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```

At the end of training, the pipeline automatically:
1. When early stopping has a positive patience, saves a best-model checkpoint under `saved_models/`.
2. Exports the trained learner to `saved_models/<model_name>_<dataset_loader>_<shape>_float32.pkl`.
3. Exports the model to `saved_models/<model_name>_<dataset_loader>_<shape>_float32.onnx`.
4. Evaluates on the test split and prints MAE, RMSE, and R².
5. Saves prediction scatter plot(s).
6. Logs all metrics and artifacts to MLflow.

For example, training `fcnplus` with NPZ inputs shaped `[1, 50, 32]` produces `fcnplus_tsai_npz_1x50x32_float32.pkl` and `.onnx`. The filename uses the internal dataset-loader key, not the user-supplied dataset name or number of targets. Keep different runs in separate output directories and rename files if consolidating them.

---

## 5. Resume training from a checkpoint

Point `model_path` to a previously saved `.pkl` file to continue training:

```yaml
model:
  model_path: ./experiments_outputs/<timestamp>/saved_models/fcnplus_tsai_npz_1x50x32_float32.pkl

operation_mode: training
```

The pipeline loads the learner and its weights, replaces its dataloaders with the configured dataset, and trains for the configured number of epochs. Remove `model_name` when setting `model_path`; the two sources are mutually exclusive. See the [TSR fine-tuning tutorial](../tutorials/how_to_finetune_a_model_zoo_model_on_my_own_dataset_tsr.md).

---

## 6. Visualize training results

Metrics (MAE, RMSE, R²) are printed to the terminal and logged in `stm32ai_main.log`. Two plots are also saved in the experiment output directory:

| File | Content |
|---|---|
| `Training_curves.png` | Train and validation loss per epoch |
| `Predictions_vs_Targets.png` | Scatter plot — single-target |
| `Predictions_vs_Targets_output_<n>.png` | Scatter plot per target — multi-target |

**Single-target — FCNPlus on Electric Motor Temperature (`pm`, MAE=1.21°C, R²=0.992, early stop at epoch ~130/200):**

*Training curves:*

![FCNPlus EMT single training curves](../img/tsr_fcnplus_emt_single_training.png)

*Predictions vs targets (test set):*

![FCNPlus EMT single scatter](../img/tsr_fcnplus_emt_single_scatter.png)

**Single-target — InceptionTime nf=8 on Electric Motor Temperature (`pm`, MAE=1.52°C, R²=0.989, early stop ~160/200):**

*Training curves:*

![InceptionTime EMT single training curves](../img/tsr_inceptiontime_emt_single_training.png)

*Predictions vs targets:*

![InceptionTime EMT single scatter](../img/tsr_inceptiontime_emt_single_scatter.png)

**Multi-target — FCNPlus on Electric Motor Temperature (4 simultaneous temperature targets, mean MAE=1.01°C, R²=0.995):**

*Training curves:*

![FCNPlus EMT multi training curves](../img/tsr_fcnplus_emt_multi_training.png)

At the end of training, per-target metrics are printed in the targets' original units:

```text
[INFO] : Multi-target detected — using BalancedMSELoss (y_std=[18.3200, 15.4700, 13.9100, 16.7800])
[INFO] : tsai performance (test) - loss=..., mae=1.006400, rmse=1.459500, r_squared=0.995300
[INFO] : tsai test target_0 MAE: 1.1870, RMSE: 1.7470, R^2: 0.9910
[INFO] : tsai test target_1 MAE: 0.9540, RMSE: 1.3050, R^2: 0.9960
[INFO] : tsai test target_2 MAE: 0.6550, RMSE: 0.9610, R^2: 0.9980
[INFO] : tsai test target_3 MAE: 1.2300, RMSE: 1.6860, R^2: 0.9960
```

Targets are numbered in column order: `target_0` is `pm`, `target_1` is `stator_tooth`, `target_2` is `stator_yoke`, and `target_3` is `stator_winding`.

*Predictions vs targets — target 0 (`pm`):*

![FCNPlus EMT multi scatter pm](../img/tsr_fcnplus_emt_multi_scatter_pm.png)

*Target 1 (`stator_tooth`):*

![FCNPlus EMT multi scatter tooth](../img/tsr_fcnplus_emt_multi_scatter_tooth.png)

*Target 2 (`stator_yoke`):*

![FCNPlus EMT multi scatter yoke](../img/tsr_fcnplus_emt_multi_scatter_yoke.png)

*Target 3 (`stator_winding`):*

![FCNPlus EMT multi scatter winding](../img/tsr_fcnplus_emt_multi_scatter_winding.png)

**Multi-target — InceptionTime nf=8 (mean MAE=1.22°C, R²=0.993):**

*Training curves:*

![InceptionTime EMT multi training curves](../img/tsr_inceptiontime_emt_multi_training.png)

```text
[INFO] : tsai performance (test) - loss=..., mae=1.216000, rmse=1.728000, r_squared=0.993400
[INFO] : tsai test target_0 MAE: 1.4440, RMSE: 2.0100, R^2: 0.9890
[INFO] : tsai test target_1 MAE: 1.1190, RMSE: 1.5760, R^2: 0.9950
[INFO] : tsai test target_2 MAE: 0.9240, RMSE: 1.2770, R^2: 0.9960
[INFO] : tsai test target_3 MAE: 1.3770, RMSE: 1.9460, R^2: 0.9940
```

*Predictions vs targets — target 0 (`pm`):*

![InceptionTime EMT multi scatter pm](../img/tsr_inceptiontime_emt_multi_scatter_pm.png)

All metrics are also logged to MLflow. See §7 for instructions.

---

## 7. Run MLflow

```bash
cd experiments_outputs
mlflow ui
```

Open the provided URL in your browser to compare runs, view metrics trends, and access saved artifacts.
