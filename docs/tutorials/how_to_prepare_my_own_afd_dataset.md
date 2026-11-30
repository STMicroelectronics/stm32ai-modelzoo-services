# How to prepare an arc fault detection dataset

Prepare separate waveform CSV files for training, validation, testing, and optionally calibration. The [AFD dataset guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/arc_fault_detection_docs/datasets.md) describes the full format and splitting rules.

## 1. Create the CSV files

For training, validation, testing, and calibration, write headerless numeric CSV files. Each row contains a fixed-length waveform followed by its class label:

```text
sample_1,sample_2,...,sample_N,label
```

With `class_names: [normal, arc]`, use `0` for normal and `1` for arc. Prediction files contain waveform values only, with no label column. Use the same feature order and sample width across splits.

Choose a model input shape `(n_channels, seq_len, 1)`. For time-domain input, each waveform must have at least `seq_len` values; for frequency-domain input, it must have at least `2 * seq_len` values before the FFT. The loader groups consecutive rows into blocks of `n_channels` and drops incomplete trailing blocks with a warning.

Split by recording or event **before** creating the files. Automatic splits operate on rows and can separate related channels or recordings. Explicit splits also prevent held-out samples from contributing to normalization statistics.

## 2. Configure training

Copy the [training configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/training_config.yaml), then replace the following fields with your paths and settings. Keep the remaining training, MLflow, and Hydra sections from the example.

```yaml
model:
  model_name: st_conv_time
  input_shape: (1, 512, 1)

dataset:
  dataset_name: afd_test_bench
  class_names: [normal, arc]
  training_path: /path/to/train.csv
  validation_path: /path/to/validation.csv
  test_path: /path/to/test.csv

preprocessing:
  downsampling: true
  normalization: true
  time_domain: true
```

Keep `dataset_name: afd_test_bench` for custom CSV data; it selects the AFD loader. Set `training.initialize_parameters_from` to a checkpoint path only if you want to warm-start training; leave it empty to train from scratch, as in the example. Choose a different input shape only when your waveform data and model are compatible with it.

## 3. Train and reuse the preprocessing

Save the edited configuration as `my_afd_training.yaml` in `arc_fault_detection/`, then run:

```bash
python stm32ai_main.py --config-path . --config-name my_afd_training.yaml
```

Check the reported dataset sizes and class distribution. Reuse the same preprocessing and original `training_path` for evaluation, quantization, and prediction when normalization is enabled. Keep test data separate from training and calibration.
