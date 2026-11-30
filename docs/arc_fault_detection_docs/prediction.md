# Arc Fault Detection (AFD) STM32 model prediction

This document provides details on how to use a pretrained AFD model for prediction (inference) on new data.
The prediction service enables users to apply their trained model to new samples and obtain predicted classes and probabilities. The inputs are the pretrained model and the data to predict on.

The details on how to use this service are provided below.

By default, prediction runs on the host machine. Setting `prediction.target` to `stedgeai_host` or `stedgeai_h7p` lets you run prediction with a quantized model on an emulated or real STM32H7P target instead; see the [AFD STM32H7P evaluation tutorial](../tutorials/how_to_evaluate_afd_model_on_stm32h7p_target.md).

## 1. Configure the YAML file

To use the prediction service, users can edit the parameters provided in the main [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/user_config.yaml) file, or alternatively directly update the configuration file provided for the prediction service [prediction_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/prediction_config.yaml).

Below is a breakdown of the main sections in the updated example config file:

### 1.1 General settings

General settings for the project, logging, and reproducibility:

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

### 1.2 Setting the model and the operation mode

Set `model_name` + `pretrained_dataset_name` (defaults to `dataset.dataset_name`) + `input_shape` + `model_precision` to load a pretrained model by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models). To use your own model, set `model_path: <path-to-your-model>` instead, pointing to a local `.keras`, `.h5`, `.tflite`, or `.onnx` file; `input_shape` is then inferred from the file. `model_name` and `model_path` are mutually exclusive: set only one. Then set the operation mode:

```yaml
model:
  model_name: st_conv_freq
  input_shape: (4,512,1)   # (n_channels, seq_len, 1)
  model_precision: w8a8_ptq

operation_mode: prediction
```

### 1.3 Prepare the dataset

Specify the path to a headerless CSV containing waveform columns only, without labels, using `prediction_path`. Ensure that `class_names` matches the classes used during training. With normalization enabled, `training_path` supplies the statistics:

```yaml
dataset:
  dataset_name: afd_test_bench  # AFD dataset name
  class_names: [normal,arc]
  training_path: ./datasets/afd_test_bench/Arc_and_Normal_train.csv
  validation_path: 
  test_path: 
  quantization_path: 
  prediction_path: ./datasets/afd_test_bench/20Arc_20Normal_predict.csv
  test_split:
  validation_split: 
  quantization_split:
  to_cache: True  # Optional, use it to cache the dataset in memory for faster access
  seed: 123
```

### 1.4 Apply preprocessing

Preprocessing options for the input data. Ensure that you use the same preprocessing as in the training:

```yaml
preprocessing:
  downsampling: False
  normalization: True
  time_domain: False
```

The `downsampling` parameter controls sequence downsampling to match the model input length. The `normalization` parameter enables standard normalization of the frame. With `time_domain: False`, the pipeline applies an FFT-based frequency-domain transformation consistent with training and quantization.

### 1.5 MLflow and Hydra

Experiment tracking and run directory configuration:

```yaml
mlflow:
  uri: ./experiments_outputs/mlruns

hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

## 2. Run prediction

If you chose to modify the [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/user_config.yaml), you can run prediction by executing the following command from the AFD folder:

```bash
python stm32ai_main.py 
```
If you chose to update the [prediction_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/prediction_config.yaml) and use it, then run the following command from the AFD folder:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name prediction_config.yaml
```

## 3. Get the prediction results

Once the prediction is complete, the predicted classes or probabilities are printed in the terminal
