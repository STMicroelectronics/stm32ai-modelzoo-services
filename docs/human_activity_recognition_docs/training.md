# Human Activity Recognition training

Train an HAR model from scratch or fine-tune a Keras model using WISDM or `mobility_v1` data. The example configuration is [`training_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/human_activity_recognition/config_file_examples/training_config.yaml).

## 1. Prepare the dataset

Prepare either a WISDM raw text file or the supported `mobility_v1` pickle splits. See [Datasets](datasets.md) for paths, label names, and split behavior.

## 2. Configure training

Choose `st_ign` or `st_gmp`, set the input shape, dataset, and preprocessing options. The example below follows the WISDM configuration:

```yaml
operation_mode: training

model:
  model_name: st_ign
  input_shape: (24, 3, 1)

dataset:
  dataset_name: wisdm
  class_names: [Jogging, Stationary, Stairs, Walking]
  training_path: ./datasets/WISDM_ar_v1.1/WISDM_ar_v1.1_raw.txt
  validation_split: 0.2
  test_split: 0.25

preprocessing:
  gravity_rot_sup: true
  normalization: false

training:
  dropout: 0.5
  batch_size: 256
  epochs: 200
  optimizer:
    Adam:
      learning_rate: 0.001
  callbacks:
    EarlyStopping:
      monitor: val_accuracy
      mode: max
      restore_best_weights: true
      patience: 60
```

`st_ign` and `st_gmp` are the use-case architectures. `dropout` is optional and applies to their dropout layers. The window length is determined by the first dimension of `model.input_shape`. Keep the preprocessing and class order consistent with evaluation and deployment.

## 3. Train the model

From the `human_activity_recognition/` directory, run:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```

To run [`user_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/human_activity_recognition/user_config.yaml), use `python stm32ai_main.py`. The trained model, logs, and plots are written under `experiments_outputs/<date_time>/`.

## 4. Review results and continue training

Training curves, confusion matrices, logs, and saved models are stored in the experiment output directory. MLflow is configured under `experiments_outputs/mlruns`; TensorBoard logs are written under the configured `logs_dir`.

To continue training from a saved Keras model, set `operation_mode: training` and `model.model_path` to that model. For a model saved by a run from `human_activity_recognition/`, this is typically `experiments_outputs/<date_time>/saved_models/best_model.keras`. When `model_path` is set, omit `model_name` and `input_shape`. See the full [`user_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/human_activity_recognition/user_config.yaml) for additional training options.
