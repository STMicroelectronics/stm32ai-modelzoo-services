# Hand Posture datasets

Hand Posture training uses recordings from the STSW-IMG035_EVK (Gesture EVK) datalogging tool. Each class has its own directory, containing one or more sensor recording sessions.

## Available dataset

| Dataset | Sensor | Classes | Recorded distance | Frames |
|:--|:--|--:|:--|--:|
| `ST_VL53L8CX_handposture_dataset` | VL53L8CX | 8 | 100–400 mm | 11,448 |

The sample dataset is available as [`ST_VL53L8CX_handposture_dataset.zip`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/hand_posture/datasets/ST_VL53L8CX_handposture_dataset.zip). Unzip it into `hand_posture/datasets/` so that `./datasets/ST_VL53L8CX_handposture_dataset` contains the class folders.

## Prepare a dataset

Extract the dataset so its class folders are at the root:

```text
dataset_directory/
├── None/
│   └── log__None__<session>/
│       └── npz/
│           └── data_*.npz
├── Like/
├── Dislike/
├── FlatHand/
├── Fist/
├── Love/
├── BreakTime/
└── CrossHands/
```

The folder names must match the class labels provided to the model. The ST gesture datalogger creates the session and `npz/` directories. Other dataset formats are not supported by this use case.

To collect more data, use the [Gesture EVK](https://www.st.com/en/embedded-software/stsw-img035.html) and add recordings under the appropriate class directories. Follow the tool's user manual for sensor setup and recording.

## Configure dataset paths

Set `training_path` to the root containing the class folders. When `validation_path` is empty, the service takes `validation_split` from the training set. When `test_path` is empty, validation data is used for evaluation.

```yaml
dataset:
  dataset_name: st_vl53l8cx
  dataset_subsetname: 8classes
  class_names: [None, Like, Dislike, FlatHand, Fist, Love, BreakTime, CrossHands]
  training_path: ./datasets/ST_VL53L8CX_handposture_dataset
  validation_path:
  validation_split: 0.2
  test_path:
```

Keep the class order consistent with the model's training configuration. For training configuration details, see [Training](training.md).
