# Time Series Regression (TSR) STM32 model prediction

This document explains how to use a pretrained TSR model for prediction (inference) on new data. The prediction service runs the model on provided samples, prints a results table, and saves scatter plots when targets are available.

By default, prediction runs on the host machine. Setting `prediction.target` to `stedgeai_host` or `stedgeai_n6` lets you run prediction with a supported ONNX model, commonly quantized, on an emulated or real STM32N6 target instead; see the [TSR STM32N6 evaluation tutorial](../tutorials/how_to_evaluate_tsr_model_on_stm32n6_target.md).

## 1. Configure the YAML file

Edit [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/user_config.yaml) or use [prediction_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/config_file_examples/prediction_config.yaml).

### 1.1 General settings

```yaml
general:
  project_name: time_series_regression
  logs_dir: logs
  saved_models_dir: saved_models
  display_figures: True
  global_seed: 123
```

### 1.2 Model and operation mode

Set `model_name` + `pretrained_dataset_name` + `input_shape` (+ `model_precision`) to load a pretrained model by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models), or `model_path: <path-to-your-model>` for a local ONNX file — `input_shape` is then auto-detected and does not need to be set. `model_name` and `model_path` are mutually exclusive: set only one. Then set `operation_mode` to `prediction`. `model_precision` is optional and defaults to `float32`.

> **Model resolution:** When using `model_name`, the pipeline selects the pretrained model by constructing an exact lookup key from `model_name`, `pretrained_dataset_name` (defaults to `dataset.dataset_name` when not set), `model.input_shape`, and `model_precision` (default: `float32`). The resolved values must match a registered entry exactly — including the `pretrained_dataset_name` that identifies which dataset the model was trained on and the `input_shape` that encodes the sequence length and channel count. This prevents accidentally loading a model trained on a different dataset or window size.

**Pretrained model from the ST Edge AI Model Explorer:**

```yaml
model:
  model_name: fcnplus
  pretrained_dataset_name: electric_motor_temperature
  input_shape: [1, 50, 32]
  model_precision: float32

operation_mode: prediction
```

**Local ONNX model (float or quantized):**

```yaml
model:
  model_path: ./experiments_outputs/<timestamp>/saved_models/fcnplus_tsai_npz_1x50x32_float32.onnx
  input_shape: [1, 50, 32]

operation_mode: prediction
```

**tsai PKL learner:**

```yaml
model:
  model_path: ./experiments_outputs/<timestamp>/saved_models/fcnplus_tsai_npz_1x50x32_float32.pkl

operation_mode: prediction
```

The pipeline detects the predictor (ONNX Runtime or native tsai) from the file extension automatically.

### 1.3 Prepare the dataset

Specify `prediction_path` pointing to an NPZ file or a DatasetFactory folder. Targets (`y`) are optional — if present, a scatter plot is generated alongside the results table.

```yaml
dataset:
  dataset_name: my_dataset
  prediction_path: ./datasets/my_dataset/predict.npz  # X required; y optional
  training_path:   ./datasets/my_dataset/train.npz    # needed for standardization stats
  seed: 123
```

**DatasetFactory folder dataset:**

```yaml
dataset:
  dataset_name: my_sensor_run
  prediction_path: ./data/live_sessions/    # folder of sessions (or single-session directory)
  training_path:   ./data/train_sessions/  # required for standardization stats
  sensors_to_use:
    - accelerometer
    - gyroscope
  target_name: target    # required for the folder-based training split

preprocessing:
  standardization: true
  window_length: 128   # must match the training config
  overlap: 0.0
  target_aggregation: mean
```

Here, every training and prediction session must contain `target.csv`: the loader applies `target_name` to all folder splits. For feature-only prediction sessions, omit `target_name` and use a labeled NPZ training split to recompute standardization, or disable standardization only if that matches training.

For Monash datasets, the prediction service reuses the validation split:

```yaml
dataset:
  dataset_name: FloodModeling1
  dataset_path: ./datasets
```

### 1.4 Apply preprocessing

Use the same preprocessing as during training:

```yaml
preprocessing:
  apply_fft: false
  standardization: true    # match training; requires training_path for stats recomputation
```

Use the same training data, split settings, and seed as in training to recompute the statistics. Do not disable standardization for a model trained on standardized inputs unless the prediction data has already been transformed equivalently.

### 1.5 MLflow and Hydra

```yaml
mlflow:
  uri: ./experiments_outputs/mlruns

hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

---

## 2. Run prediction

From the TSR root:

```bash
python stm32ai_main.py
```

To use a dedicated config:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name prediction_config.yaml
```

---

## 3. Get the prediction results

The prediction service prints the first 100 rows to the terminal. Columns are `sample_index`, one `prediction_i` per output, and — when targets are available — one `target_i` per output.

**Single-target:**

```text
+----------------+----------------+----------+
| sample_index   | prediction_0   | target_0 |
+================+================+==========+
| 0              | 0.321400       | 0.310100 |
| 1              | 0.891200       | 0.900100 |
| 2              | 0.145300       | 0.138800 |
| ...            | ...            | ...      |
+----------------+----------------+----------+
```

**Multi-target** (one column per output):

```text
+----------------+----------------+----------------+----------+----------+
| sample_index   | prediction_0   | prediction_1   | target_0 | target_1 |
+================+================+================+==========+==========+
| 0              | 1.823000       | 1.412000       | 1.801000 | 1.387000 |
| 1              | 3.014000       | 2.105000       | 3.076000 | 2.244000 |
| ...            | ...            | ...            | ...      | ...      |
+----------------+----------------+----------------+----------+----------+
```

A line plot is saved for each output to the experiment output directory. Predictions are drawn as a solid line; when targets are available they are overlaid as a dashed line on the same graph.

**Single-target** — saved as `prediction_plot_predict.png`:

![FCNPlus prediction line plot — FloodModeling1 validation split](../img/tsr_fcnplus_floodmodeling1_prediction.png)

**Multi-target** — one file per output: `prediction_plot_predict_output_0.png`, `prediction_plot_predict_output_1.png`, ...

Results and plots are also logged to MLflow.
