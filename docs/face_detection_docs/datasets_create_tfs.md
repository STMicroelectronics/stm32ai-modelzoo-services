# Dataset create TFS

`dataset_create_tfs.py` creates the `.tfs` label files read by the Face Detection services. TFS stands for TensorFlow Strings: a `.tfs` file is a serialized float32 tensor that holds the labels of one image, padded to a fixed number of boxes. It replaces the `.txt` file in the evaluation. The tool is located in [face_detection/datasets/dataset_create_tfs](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/face_detection/datasets/dataset_create_tfs).

## Configure the tool

The input folders contain `.jpg` images and their YOLO Darknet `.txt` labels (see the [dataset converter](datasets_converter.md)). Edit [dataset_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/face_detection/datasets/dataset_create_tfs/dataset_config.yaml):

```yaml
dataset:
  dataset_name: wider_face
  training_path: <training-set-directory>
  validation_path: <validation-set-directory>   # Optional
  test_path: <test-set-directory>               # Optional

settings:
  max_detections: 20
  exclude_unlabeled_images: True
```

- `training_path` is required. `validation_path` and `test_path` can be left empty.
- `max_detections` is the number of labels each `.tfs` file holds. Images with more faces are discarded: no `.tfs` file is created for them, so the services ignore them. If it is not set, the largest number of labels found in `training_path` is used for all the folders. Use the [dataset analysis](datasets_analysis.md) tool to choose it.
- `exclude_unlabeled_images` is `True` to skip the images without labels, which are then ignored by the services. If it is `False`, they are kept with an empty label.

## Run the tool

Run the script from its folder:

```bash
python dataset_create_tfs.py
```

To use a configuration file located elsewhere, for example from `face_detection/datasets`:

```bash
python dataset_create_tfs/dataset_create_tfs.py --config-path ./dataset_create_tfs/ --config-name dataset_config.yaml
```

The `.tfs` files are created in the same folders as the images. Any `.tfs` file already present in these folders is deleted first. The tool reports the number of images, of discarded images, of remaining examples, and of background images.
