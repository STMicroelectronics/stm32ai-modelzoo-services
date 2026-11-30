# Time Series Regression (TSR) STM32 model evaluation

This document explains how to evaluate a pretrained TSR model using the evaluation service. The service computes MAE, RMSE, and R² on a specified dataset split and saves prediction scatter plots.

By default, evaluation runs on the host machine. Setting `evaluation.target` to `stedgeai_host` or `stedgeai_n6` lets you evaluate a supported ONNX model, commonly quantized, on an emulated or real STM32N6 target instead; see the [TSR STM32N6 evaluation tutorial](../tutorials/how_to_evaluate_tsr_model_on_stm32n6_target.md).

## 1. Configure the YAML file

To evaluate a pretrained TSR model, edit the main [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/user_config.yaml) or use the minimal configuration provided in [evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/config_file_examples/evaluation_config.yaml).

### 1.1 Set the model and operation mode

Set `model_name` + `pretrained_dataset_name` + `input_shape` (+ `model_precision`) to load a pretrained model by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models). To evaluate your own model, set `model_path: <path-to-your-model>` instead, pointing to a local ONNX file — `input_shape` is auto-detected and does not need to be set. `model_name` and `model_path` are mutually exclusive: set only one. Then set `operation_mode` to `evaluation`. `model_precision` is optional and defaults to `float32`.

> **Model resolution key:** When loading a pretrained model by name, the pipeline constructs a lookup key from `model_name`, `pretrained_dataset_name` (defaults to `dataset.dataset_name` when not set), `model.input_shape`, and `model_precision` (default: `float32`). The resolved values must match a registered entry. If the exact combination is not in the registry, a `ValueError` is raised. Make sure `pretrained_dataset_name` matches the dataset the pretrained model was trained on.

**Evaluating a pretrained model from the ST Edge AI Model Explorer:**

```yaml
model:
  model_name: fcnplus
  pretrained_dataset_name: electric_motor_temperature
  input_shape: [1, 50, 32]   # [1, n_channels, seq_len]
  model_precision: float32

operation_mode: evaluation
```

**Evaluating a locally trained ONNX model:**

```yaml
model:
  model_path: ./experiments_outputs/<timestamp>/saved_models/fcnplus_tsai_npz_1x50x32_float32.onnx
  input_shape: [1, 50, 32]

operation_mode: evaluation
```

**Evaluating a tsai learner (PKL):**

```yaml
model:
  model_path: ./experiments_outputs/<timestamp>/saved_models/fcnplus_tsai_npz_1x50x32_float32.pkl

operation_mode: evaluation
```

The pipeline infers the evaluator (ONNX Runtime or native tsai) from the file extension automatically.

### 1.2 Prepare the dataset

**Monash dataset:**

```yaml
dataset:
  dataset_name: FloodModeling1
  dataset_path: ./datasets
  seed: 123
```

For a Monash dataset, the pipeline uses the archive's held-out split as its validation and test data.

**External NPZ dataset:**

```yaml
dataset:
  dataset_name: my_dataset
  test_path: ./datasets/my_dataset/test.npz
  training_path: ./datasets/my_dataset/train.npz  # required for standardization stats
  seed: 123
```

**DatasetFactory folder dataset:**

```yaml
dataset:
  dataset_name: my_sensor_run
  test_path:     ./data/test_sessions/    # folder of sessions (or single-session directory)
  training_path: ./data/train_sessions/  # required for standardization stats
  sensors_to_use:
    - accelerometer    # CSV base-name (without .csv) of the feature channel
    - gyroscope        # must match the filenames used during training exactly
  target_name: target

preprocessing:
  standardization: true
  window_length: 128   # must match the training config
  overlap: 0.0
  target_aggregation: mean
```

Split precedence for external datasets:
1. `test_path` if provided → evaluate on test set.
2. `validation_path` if provided → evaluate on validation set.
3. `training_path` as fallback: a test split is carved automatically from the training data using `test_split` (default 20 %). Evaluation runs on that carved subset, not the full training set.

### 1.3 Apply preprocessing

Preprocessing must match exactly the settings used during training:

```yaml
preprocessing:
  apply_fft: false
  standardization: true    # must match training; stats are recomputed from training_path
  # standardization: false # use only when training_path is unavailable (standalone checkpoint)
```

> **Note:** Standardization statistics are **not** embedded in the model. When `standardization: true`, the pipeline recomputes mean and standard deviation from the configured training split and applies them to evaluation data. Use the same training data, split settings, and seed as in the original run. If those statistics are unavailable, disable standardization only when the inputs have already been transformed equivalently; otherwise the result can be invalid.

---

## 2. Evaluate your model

If you modified [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/user_config.yaml), run from the TSR root:

```bash
python stm32ai_main.py
```

To use a dedicated config file:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name evaluation_config.yaml
```

---

## 3. Visualize the evaluation results

Metrics are printed to the terminal and written to `stm32ai_main.log`.

**Single-target (ONNX model, `Float` or `Quantized` depending on the model):**

```text
ONNX Float test MAE: 0.0042
ONNX Float test RMSE: 0.0059
ONNX Float test R^2: 0.9032
```

**Single-target (tsai PKL model):**

```text
Tsai test MAE: 0.0042
Tsai test RMSE: 0.0059
Tsai test R^2: 0.9032
```

**Multi-target** (per-target metrics also printed):

```text
ONNX Float test MAE: 1.0064
ONNX Float test RMSE: 1.4595
ONNX Float test R^2: 0.9953
ONNX Float test target_0 MAE: 1.1869, RMSE: 1.7467, R^2: 0.9915
ONNX Float test target_1 MAE: 0.9536, RMSE: 1.3047, R^2: 0.9965
ONNX Float test target_2 MAE: 0.6552, RMSE: 0.9610, R^2: 0.9976
ONNX Float test target_3 MAE: 1.2297, RMSE: 1.6862, R^2: 0.9958
```

Targets are numbered in the order of the columns in `y`.

With `chain_eqe`, the float and quantized models are evaluated in turn and logged separately (`float_test_*` / `quant_test_*` in MLflow, "Float" / "Quantized" in the logs).

Prediction scatter plots are saved in the experiment output directory:

**Single-target** — `Predictions_vs_Targets.png` (FCNPlus on FloodModeling1, R²=0.903):

![FCNPlus scatter](../img/tsr_fcnplus_floodmodeling1_scatter.png)

**Multi-target** — one file per output (`Predictions_vs_Targets_output_<n>.png`).

All metrics are also logged to MLflow. Run `mlflow ui` from `experiments_outputs/` to view them.
