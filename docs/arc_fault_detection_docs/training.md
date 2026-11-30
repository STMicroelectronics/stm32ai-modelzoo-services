# Arc Fault Detection (AFD) STM32 model training

This document describes a reproducible training workflow for the Arc Fault Detection (AFD) use case, which consists of binary classification between electrical *normal* and *arc* conditions.

The workflow begins by ensuring that the dataset follows the required format and structure. Next, the YAML configuration file is checked to confirm that it includes all necessary parameters for training. Once these prerequisites are met, the Python training script is launched with the appropriate arguments. After training, the results can be evaluated using various tools, which are introduced at the end of this tutorial.

---

## 1. Prepare the dataset

The AFD dataset is provided as CSV files where each file has the following format:
- Columns 0..N-2 = time series samples
- Column N-1 = label (0 = normal, 1 = arc)

Typical files are:
- Arc_and_Normal_train.csv
- Arc_and_Normal_val.csv (optional; if not provided, a validation split is created according to `validation_split`)
- Arc_and_Normal_test.csv (optional; if not provided, a test split is created according to `test_split`)

The reference configuration stores these files under `./datasets/`; custom CSV files can be placed elsewhere and specified by path.

Basic sanity checks:
- No NaN/Inf
- Correct label set {0,1}
- Consistent sampling length. The target length before any FFT is `model.input_shape[1]` for time-domain inputs and `2 * model.input_shape[1]` for frequency-domain inputs. Each raw waveform must be at least that long; enable `preprocessing.downsampling` to select evenly spaced samples when it is longer.

## 2. Create your configuration file
### 2.1 Overview

Training is driven by a YAML configuration file. A ready-to-use [training configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/training_config.yaml) is provided. The main sections are:

- `general`, describes your project, including project name, directory where to save models, etc.
- `model`, provides information about the model, like the model path and the model input shape
- `operation_mode`, a string describing the operation mode of the model zoo. It is set to "training" for this tutorial.
- `dataset`, describes the used dataset, including directory paths, class names, etc.
- `preprocessing`, parameters used to perform some processing on the waveform data
- `training`, specifies the training setup, including batch size, number of epochs, optimizer, callbacks, etc.
- `mlflow`, specifies the folder to save MLflow logs.
- `hydra`, specifies the folder to save Hydra logs.

In the following, we give a brief description of each of these sections.

### 2.2 General settings

The first section of the configuration file is the `general` section that provides information about the project.

```yaml
general:
  project_name: afd
  logs_dir: logs
  saved_models_dir: saved_models
  display_figures: True
  global_seed: 123
  gpu_memory_limit: 4
  deterministic_ops: True

```
- `project_name`: experiment name used to track runs in MLflow.
- `logs_dir`: output subdirectory containing logs (TensorBoard traces, CSV metrics, etc.).
- `saved_models_dir`: output subdirectory containing exported models (best and last-epoch checkpoints).
- `display_figures`: whether to display figures at the end of the run (training curves, confusion matrices, etc.).
- `global_seed`: random seed used to improve reproducibility.
- `gpu_memory_limit`: maximum GPU memory allocated to the process (in GB).
- `deterministic_ops`: enable deterministic TensorFlow operations when available.

The `logs_dir` attribute is the name of the directory where the MLflow and TensorBoard files are saved. The `saved_models_dir` attribute is the name of the directory where models are saved, which includes the trained model. Both `logs_dir` and `saved_models_dir` are typically located under the experiment output directory (e.g., `./experiments_outputs/<date_time_of_your_run>/`), while the `.hydra` directory contains configuration logs for the run.

### 2.3 Model section settings

The `model` section specifies which neural network architecture is used and what input tensor shape it expects.

```yaml
model:
  # model_path: /path/to/compatible_model.keras
  model_name: st_conv_freq
  input_shape: (4,512,1)
```

- `model_path`: (Optional) Path to a pretrained model file (for example a `.keras` file) to fine-tune.
- `model_name`: Name of a registered architecture, such as `st_conv_freq` or `st_dense_time`. See [AFD models](models.md) for the full list.
- `input_shape`: Expected input tensor shape. For the AFD reference pipeline, inputs are shaped as `(n_channels, seq_len, 1)`.

**Usage notes:**
- Use `model_path` if you want to load and fine-tune an existing model. `input_shape` is then inferred automatically from that model file (reliably so for `.h5`/`.keras`, which always carry a concrete shape).
- Use `model_name` if you want to build a predefined architecture. In this case `input_shape` is mandatory. Remove `model_name` when using `model_path`; the two sources are mutually exclusive.
- Ensure that `input_shape` matches the shape of your preprocessed data.

This section allows you to flexibly choose between training a new model or leveraging an existing one, depending on your project requirements.

### 2.4 Dataset specification

Dataset paths and split strategy are defined in the `dataset` section. Below is the reference configuration used by `training_config.yaml`:

```yaml
dataset:
  dataset_name: afd_test_bench  # AFD dataset name
  class_names: [normal,arc]
  training_path: ./datasets/afd_test_bench/Arc_and_Normal_train.csv
  validation_path: ./datasets/afd_test_bench/Arc_and_Normal_val.csv
  test_path: ./datasets/afd_test_bench/Arc_and_Normal_test.csv
  quantization_path:
  prediction_path: 
  test_split:
  validation_split:
  quantization_split:
  to_cache: True  # Optional, use it to cache the dataset in memory for faster access
  seed: 123
```
- `dataset_name`: Set to `afd_test_bench` to select the AFD loader, including for custom CSV files.
- `class_names`: List of class labels, e.g., [normal, arc].
- `training_path`: Path to the training CSV file.
- `validation_path`: Path to the validation CSV file (optional, used if provided).
- `test_path`: Path to the test CSV file (optional, used if provided).
- `quantization_path`: Path to the quantization CSV file (optional).
- `test_split`: Fraction of data to use for testing (float between 0 and 1). Defaults to `0.2` if left blank (ignored if `test_path` is provided).
- `validation_split`: Fraction of data to use for validation if no validation file is provided. Defaults to `0.2` if left blank (ignored if `validation_path` is provided).
- `quantization_split`: Fraction of batches used for quantization, selected from `quantization_path` when provided or the training set otherwise. In quantization modes it defaults to `1.0` if left blank.
- `to_cache`: Boolean flag to cache the dataset in memory for faster access.
- `seed`: Integer seed for reproducible data splits.

Split precedence during training is:
- if `validation_path` is provided, it is used; otherwise, `validation_split` is applied to the training set;
- if `test_path` is provided, it is used; otherwise, `test_split` is applied to the remaining training set.

In other words, explicit `*_path` values take priority over `*_split` values. See [Datasets documentation](datasets.md#3-splitting-strategy) for the full splitting and quantization-sampling reference.

### 2.5 Dataset preprocessing

Each CSV row is interpreted as a waveform sample. Before feeding data to the network, the loader applies preprocessing so that tensors match `model.input_shape`.
For the AFD reference pipeline, preprocessing consists of:
- Optional downsampling to a target length  
  `target_length` = `model.input_shape[1]` in the time domain, and  
  `target_length` = 2 x `model.input_shape[1]` in the frequency domain,
- Optional conversion to the frequency domain via FFT magnitude (enabled when `time_domain: False`) and keeping only `model.input_shape[1]` frequency bins.
- Optional normalization (recommended for training stability).
- Grouping of rows into blocks of `model.input_shape[0]` (`n_channels`) — see [Datasets documentation](datasets.md#2-data-format) for exactly how rows are grouped and why row order matters.

Example YAML configuration:
```yaml
preprocessing:
  downsampling: False
  normalization: True
  time_domain: False
```
- `downsampling`: If `True`, the input waveform is downsampled to the target length.
- `time_domain`: If `False`, the pipeline computes the magnitude of the FFT and keeps `seq_len` frequency bins; if `True`, it stays in time domain.
- `normalization`: If `True`, normalization parameters are estimated from the full training CSV before automatic splitting and applied to all splits. Use explicit split files to prevent held-out samples from contributing to these statistics.

### 2.6 Training parameters

The `training` section of the configuration file specifies the parameters for the training process, including batch size, number of epochs, optimizer, callbacks, and model saving options. Here after, an example configuration snippet for the `training` section (AFD classification):

```yaml
training:
  initialize_parameters_from:
  batch_size: 256
  epochs: 40
  optimizer:
    Adam:
      learning_rate: 0.01
  callbacks:          # Optional section
    ReduceLROnPlateau:
      monitor: val_accuracy
      mode: max
      factor: 0.5
      patience: 10
      min_lr: 1.0e-05
    EarlyStopping:
      monitor: val_accuracy
      mode: max
      restore_best_weights: true
      patience: 70
```

- `initialize_parameters_from`: (Optional) Path to a previously saved model to be used to initialize the parameters of the loaded or created model.
- `batch_size`: Number of samples per gradient update.
- `epochs`: Number of training epochs.
- `optimizer`: Optimizer configuration (e.g., Adam with a specified learning rate).
- `callbacks`: (Optional) TensorFlow callbacks for training control, such as learning rate scheduling and early stopping.

`initialize_parameters_from` warm-starts training from a `.keras` or `.h5` checkpoint. The complete model must be compatible: layer counts, names, types, and weight shapes are checked before any weights are copied. If the check fails, the whole initialization is skipped with a warning and the original model weights are retained. The example configuration leaves this field empty, so training starts from randomly initialized weights. For a walkthrough, see the [AFD fine-tuning tutorial](../tutorials/how_to_finetune_a_model_zoo_model_on_my_own_dataset_afd.md).

All TensorFlow optimizers can be used in the `optimizer` subsection. All TensorFlow callbacks can be used in the `callbacks` subsection, except for `ModelCheckpoint`, `TensorBoard`, and `CSVLogger`, which are built-in and cannot be redefined.

### 2.7 Hydra and MLflow settings

The `mlflow` and `hydra` sections must always be present in the YAML configuration file. The `hydra` section specifies the experiment output directory. The example below names it using the date and time; configure distinct directories for concurrent runs or runs started within the same second.

```yaml
hydra:
   run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

The `mlflow` section is used to specify the location and name of the directory where MLflow files are saved, as shown below:

```yaml
mlflow:
   uri: ./experiments_outputs/mlruns
```

## 3. Train your model

To launch your model training using a real dataset, run the following command from the AFD folder:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```
The trained model can be found under `./experiments_outputs/` (in the run's `saved_models/` folder).

## 4. Model evaluation

After training completes, the best checkpoint is evaluated on the validation set and (if configured) on the test set.
If `general.display_figures` is set to `True`, the run also produces and/or displays confusion matrices and training curves.

## 5. Visualize training results

All training artifacts, figures, and models are saved under the output directory specified in the config file, for example:

```yaml
hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```
By default, the output directory is `./experiments_outputs/<date_time_of_your_run>/`. Note that this directory will not exist until you run the model zoo at least once.

This directory typically contains:
- `.hydra/`: Hydra configuration logs
- `logs/`: TensorBoard logs and `train_metrics.csv`
- `saved_models/`: best and last-epoch model checkpoints
- `stm32ai_main.log`: run log
- exported plots (training curves and confusion matrices)

## 6. Run TensorBoard

To visualize the training curves logged by TensorBoard, go to the output directory (by default, `./experiments_outputs/<date_time_of_your_run>/`) and run:

```bash
cd experiments_outputs/<date_time_of_your_run>/
tensorboard --logdir logs
```

And open the URL `http://localhost:6006` in your browser.

## 7. Run MLflow

MLflow logs parameters, metrics, and artifacts for each run and provides a web UI to compare experiments.
To browse results across runs, start the MLflow UI:
```bash
cd experiments_outputs
mlflow ui
```
And open the given IP address in your browser.
