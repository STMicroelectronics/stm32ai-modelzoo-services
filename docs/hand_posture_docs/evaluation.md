# Hand Posture evaluation

Evaluate a float Keras Hand Posture model against a test dataset. The service reports classification metrics and saves a confusion matrix. Start with [`evaluation_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/hand_posture/config_file_examples/evaluation_config.yaml).

## 1. Configure the evaluation

Set `operation_mode` to `evaluation`, provide a model path, and use the same class order and preprocessing as the model's training run:

```yaml
operation_mode: evaluation

model:
  model_path: /path/to/hand_posture_model.keras

dataset:
  dataset_name: st_vl53l8cx
  dataset_subsetname: 8classes
  class_names: [None, Like, Dislike, FlatHand, Fist, Love, BreakTime, CrossHands]
  test_path: ./datasets/ST_VL53L8CX_handposture_dataset

preprocessing:
  Max_distance: 400
  Min_distance: 100
  Background_distance: 120
```

If `test_path` is not set, provide `training_path` and the matching `validation_split` so the service can use validation data.

## 2. Run evaluation

From the `hand_posture/` directory:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name evaluation_config.yaml
```

To use [`user_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/hand_posture/user_config.yaml), run `python stm32ai_main.py`.

## 3. Review results

Metrics are printed to the terminal and written to `stm32ai_main.log` in `experiments_outputs/<date_time>/`. The confusion matrix is saved in the same experiment directory. MLflow results can be viewed by running `mlflow ui` from `experiments_outputs/`.
