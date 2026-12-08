# Hand Posture training

Train a Hand Posture model from scratch or fine-tune a Keras model using a recorded ST ToF dataset. The example configuration is [`training_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/hand_posture/config_file_examples/training_config.yaml).

## 1. Prepare the dataset

Arrange the Gesture EVK recordings in one directory per class. See [Datasets](datasets.md) for the supported layout and available sample data.

## 2. Configure training

Set the dataset, model, ToF preprocessing, and training sections. The distance thresholds below are in millimeters:

```yaml
operation_mode: training

model:
  model_name: st_cnn2d_handposture
  input_shape: (8, 8, 2)

dataset:
  dataset_name: st_vl53l8cx
  dataset_subsetname: 8classes
  class_names: [None, Like, Dislike, FlatHand, Fist, Love, BreakTime, CrossHands]
  training_path: ./datasets/ST_VL53L8CX_handposture_dataset
  validation_split: 0.2

preprocessing:
  Max_distance: 400
  Min_distance: 100
  Background_distance: 120

data_augmentation:
  random_flip:
    mode: horizontal

training:
  batch_size: 32
  epochs: 100
  dropout: 0.2
  optimizer:
    Adam:
      learning_rate: 0.01
```

`Max_distance` and `Min_distance` filter frames outside the allowed sensor range. `Background_distance` removes zones beyond the configured gap behind the hand. Preprocessing must match the settings used for the selected model.

### 2.1 Data augmentation

Data augmentation applies transforms to training frames to reduce overfitting. Horizontal mirroring can also help balance left- and right-hand postures. Augmentation is applied during training only, not during evaluation.

```yaml
data_augmentation:
  random_flip:
    mode: horizontal
```

The `mode` can be `horizontal`, `vertical`, or `horizontal_and_vertical`. For most hand postures, use horizontal flipping only. Omit the `data_augmentation` section when augmentation is not needed.

## 3. Train the model

From the `hand_posture/` directory, run:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```

The run creates `experiments_outputs/<date_time>/`, including logs, plots, and saved models. From the `hand_posture/` directory, the trained model is saved as `experiments_outputs/<date_time>/saved_models/best_model.keras`. Use `python stm32ai_main.py` to run the settings in [`user_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/hand_posture/user_config.yaml).

## 4. Review results and continue training

Training and evaluation metrics are written to the run log and MLflow. TensorBoard logs are stored under the experiment output directory; launch TensorBoard with:

```bash
tensorboard --logdir logs
```

To continue from a saved Keras model, set `model.model_path` to the model file and keep `operation_mode: training`. To resume an interrupted training, set `training.resume_training: true` and point `model.model_path` to `experiments_outputs/<date_time>/saved_models/best_augmented_model.keras`, which includes the data augmentation layers. Do not set `model_name` or `input_shape` when using `model_path`.

Further training options, including layer freezing and callbacks, are available in the full [`user_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/hand_posture/user_config.yaml).
