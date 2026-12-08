# Human Activity Recognition evaluation

Evaluate a float Keras HAR model on a test or validation dataset. The service reports classification metrics and generates a confusion matrix. Start with [`evaluation_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/human_activity_recognition/config_file_examples/evaluation_config.yaml).

## 1. Configure the evaluation

Set `operation_mode` to `evaluation`, provide the model path, and set dataset labels and preprocessing to match the model:

```yaml
operation_mode: evaluation

model:
  model_path: /path/to/har_model.keras

dataset:
  dataset_name: wisdm
  class_names: [Jogging, Stationary, Stairs, Walking]
  training_path: ./datasets/WISDM_ar_v1.1/WISDM_ar_v1.1_raw.txt
  validation_split: 0.2
  test_split: 0.25

preprocessing:
  gravity_rot_sup: true
  normalization: false
```

For `mobility_v1`, provide the applicable train and test `.pkl` paths instead. See [Datasets](datasets.md) for details.

## 2. Run evaluation

From the `human_activity_recognition/` directory:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name evaluation_config.yaml
```

To use [`user_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/human_activity_recognition/user_config.yaml), run `python stm32ai_main.py`.

## 3. Review results

Metrics are printed to the terminal. The confusion matrix, plots, and `stm32ai_main.log` are saved under `experiments_outputs/<date_time>/`. MLflow results can be viewed by running `mlflow ui` from `experiments_outputs/`.
