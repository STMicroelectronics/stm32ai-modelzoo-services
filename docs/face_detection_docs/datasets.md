# Face Detection datasets

This guide describes the dataset format read by the Face Detection services, the tools that prepare a custom dataset, and the `dataset` section attributes.

## 1. Dataset format

The evaluation service reads a flat folder, without sub-folders, that contains for each example:

- a `.jpg` image;
- a `.tfs` label file with the same name, for example `image_1.jpg` and `image_1.tfs`.

```text
test_set/
   image_1.jpg
   image_1.tfs
   image_2.jpg
   image_2.tfs
```

A `.tfs` file is a serialized float32 tensor of shape `[max_detections, 5]`. Each row is a face, `[class_id, x_center, y_center, width, height]`, with the box coordinates normalized to [0, 1]. Unused rows are filled with zeros. `class_id` is the index of the class in `dataset.class_names`; the pretrained models detect a single class, so use `class_names: [face]`. Images without a `.tfs` file are ignored.

The quantization and prediction services read the `.jpg` images only, directly in the folder.

## 2. Prepare a custom dataset

Your annotations must be in YOLO Darknet format before the `.tfs` files are generated: one `.txt` file per image, with one `class_id x_center y_center width height` line per face, normalized to [0, 1]. Run the tools from their folder in [face_detection/datasets](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/face_detection/datasets):

1. If your annotations are in COCO, Pascal VOC, or KITTI format, convert them with the [dataset converter](datasets_converter.md).
2. Optionally, inspect the number of faces per image and choose `max_detections` with the [dataset analysis](datasets_analysis.md) tool.
3. Generate the `.tfs` files with the [dataset create TFS](datasets_create_tfs.md) tool.

## 3. The `dataset` section

```yaml
dataset:
  dataset_name: widerface                 # Optional. Must be widerface to load a pretrained model by name
  class_names: [face]                     # Names of the classes
  training_path: <training-set-directory>
  validation_path: <validation-set-directory>
  validation_split: 0.2
  test_path: <test-set-directory>
  quantization_path: <calibration-images-directory>
  quantization_split: 0.01
  prediction_path: <images-to-predict-directory>
```

| Attribute | Description |
|---|---|
| `dataset_name` | Name of the dataset, `unnamed` by default. It is also used to select the pretrained model, see the [Models guide](models.md). |
| `class_names`, `classes_file_path` | The class names, as a list or as a text file with one class name per line. One of them is required, except for `quantization`, `benchmarking`, and `chain_qb`. |
| `test_path` | Folder of `.jpg` and `.tfs` files used for evaluation. |
| `training_path`, `validation_path` | Folders of `.jpg` and `.tfs` files. Without `test_path`, the evaluation uses `validation_path`, or else a part of `training_path` selected by `validation_split`. `training_path` is also the calibration set of the quantization when `quantization_path` is empty. |
| `validation_split` | Fraction of `training_path` used for the evaluation when there is no test or validation set. It must be between 0 and 1 (excluded). Default: `0.2`. |
| `quantization_path` | Folder of calibration `.jpg` images. No labels are needed. |
| `quantization_split` | Fraction of the calibration images to use, between 0 and 1. `0` quantizes with random data. By default, all the images are used. |
| `prediction_path` | Folder of the `.jpg` images to predict. It is required for `prediction` and must exist. |
| `seed` | Seed used to shuffle the images and to split the data. Default: `123`. |

At least `test_path` or `training_path` is required for the `evaluation` and `chain_eqe`/`chain_eqeb` modes.
