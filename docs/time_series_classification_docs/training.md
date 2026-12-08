# Time Series Classification training

Train a tsai classifier on a UCR/UEA dataset or a custom NPZ or CSV dataset. The service exports both a resumable tsai learner and an ONNX model. Start with [`training_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/training_config.yaml).

## 1. Prepare the dataset

Choose a supported archive dataset or prepare labelled NPZ/CSV splits. See [Datasets](datasets.md) for supported formats, expected array shapes, and class ordering.

## 2. Configure training

Set a registered architecture, dataset, preprocessing, and training parameters:

```yaml
operation_mode: training

model:
  model_name: inceptiontime
  # input_shape is inferred from the dataset when training from scratch.
  # arch_params:
  #   nf: 32

dataset:
  dataset_name: custom_home_devices
  training_path: ./datasets/custom_home_devices/train.npz
  test_path: ./datasets/custom_home_devices/test.npz
  class_names: [Kettle, Toaster, Washing Machine, Tumbler, Dishwasher, Fridge/Freezer]
  validation_split: 0.2

preprocessing:
  apply_fft: false
  standardization: true

training:
  batch_size: 64
  epochs: 50
  loss: cross_entropy
  label_smoothing: 0.0
  optimizer:
    Adam:
      learning_rate: 0.001
  early_stopping:
    patience: 10
    monitor: valid_loss
```

`loss` can be `cross_entropy` or `weighted_cross_entropy` for imbalanced classes. `preprocessing.standardization` uses statistics computed from the model-fitting portion of the training data.

Optional preprocessing includes FFT conversion (`apply_fft`) and fixed-length windowing. `window_length` and `overlap` (in `[0.0, 1.0)`) divide each original series into fixed-length windows. Windowing is applied after the splits are made, so windows from the same series never cross split boundaries. Use the same preprocessing settings in every later operation.

For a custom architecture configuration, set `model.arch_params`. See [Models](models.md) for registered architectures.

## 3. Train the model

From `time_series_classification/`, run:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```

To run [`user_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/user_config.yaml), use `python stm32ai_main.py`. Experiment output is written under `experiments_outputs/<date_time>/`.

## 4. Review and resume training

Training metrics and logs are saved with the run. The `experiments_outputs/<date_time>/saved_models/` directory contains the tsai learner and its ONNX export, named `<model_name>_<dataset_name>_<input_shape>_float32.pkl` and `.onnx`, for example `inceptiontime_custom_home_devices_1x1x720_float32.onnx`. From the `time_series_classification/` directory, continue training by setting `model.model_path` to `experiments_outputs/<date_time>/saved_models/<model_name>_<dataset_name>_<input_shape>_float32.pkl` with `operation_mode: training`.

Use the same class order and preprocessing for subsequent evaluation, quantization, and prediction. See [Evaluation](evaluation.md) and [Quantization](quantization.md).
