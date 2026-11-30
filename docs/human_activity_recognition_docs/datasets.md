# Human Activity Recognition datasets

The HAR service supports the WISDM accelerometer dataset and the ST `mobility_v1` dataset. Other dataset formats are not supported by the current pipeline.

## WISDM

Download and extract the [WISDM dataset](https://www.cis.fordham.edu/wisdm/dataset.php). Set `dataset.training_path` to its `WISDM_ar_v1.1_raw.txt` file. The service uses the accelerometer axes, maps the activities to four labels, and splits the recordings into windows using the model's input window length.

The WISDM labels are `Jogging`, `Stationary`, `Stairs`, and `Walking`, and `class_names` must list them in this order. `Stationary` groups sitting and standing; `Stairs` groups upstairs and downstairs.

```yaml
dataset:
  dataset_name: wisdm
  class_names: [Jogging, Stationary, Stairs, Walking]
  training_path: ./datasets/WISDM_ar_v1.1/WISDM_ar_v1.1_raw.txt
  validation_split: 0.2
  test_split: 0.25
```

When using a single WISDM file, provide it as `training_path`. The pipeline creates a test split using `test_split`, then creates validation data from the remaining training data.

## `mobility_v1`

The ST `mobility_v1` dataset is supplied as `.pkl` train and test splits. A small sample is available in [`human_activity_recognition/datasets/mobility_v1/`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/human_activity_recognition/datasets/mobility_v1) for testing the workflow. It is not representative of the full dataset.

Set `training_path` and `test_path` to the corresponding pickle files. `class_names` must be `[Stationary, Walking, Jogging, Biking]`, in this order. See the [training examples](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/human_activity_recognition/config_file_examples) for the applicable configuration.

## Preprocessing and window length

Set `model.input_shape` to the model's frame shape, for example `(24, 3, 1)`. The window length is read from the model input shape. `preprocessing.gravity_rot_sup` controls gravity rotation and high-pass suppression; `preprocessing.normalization` controls standard normalization. These settings must match those used to train the model.

See [Training](training.md) for a complete configuration example.
