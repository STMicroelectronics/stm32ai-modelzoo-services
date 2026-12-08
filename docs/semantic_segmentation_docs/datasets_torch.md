# PyTorch Semantic Segmentation datasets

This guide describes the datasets supported by the PyTorch semantic-segmentation service: COCO-Stuff, its person/background variant, and custom datasets. Dataset selection and label handling are controlled by `dataset.dataset_name`.

## Dataset names and label mappings

| `dataset_name` | `num_classes` | Label handling |
|---|---:|---|
| `cocostuff` | 171 | Remaps the valid COCO-Stuff labels to IDs `0`-`170`. |
| `cocostuff_person` | 2 | Maps person to `1`, other valid COCO-Stuff labels to background `0`. |
| `custom` | Set for your dataset | Keeps mask IDs unchanged; it does not apply COCO-Stuff filtering or remapping. |

### COCO-Stuff

The COCO-Stuff loader expects the 182 raw label IDs used by the annotations. It excludes the invalid/missing IDs `11`, `25`, `28`, `29`, `44`, `65`, `67`, `68`, `70`, `82`, and `90`, then remaps the remaining 171 labels consecutively to `0`-`170`. The void label `255` and excluded IDs are treated as ignored pixels.

A typical folder layout is:

```text
datasets/coco/
├── images/
│   ├── train2017/
│   └── val2017/
└── annotations/
    └── seg_ann/
        ├── train2017/
        └── val2017/
```

Configure `dataset_name: cocostuff` and `num_classes: 171`. The supplied [STDC training config](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/stdc/training_config.yaml) and [BiSeNetV2 training config](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/bisenet/training_config.yaml) use this dataset.

### COCO-Stuff person/background

Configure `dataset_name: cocostuff_person` and `num_classes: 2`. The raw COCO-Stuff person label (ID `0`) becomes class `1`; every other valid COCO-Stuff label becomes background class `0`. The excluded IDs and void label `255` are ignored.

For labeled training, validation, and test splits, this mode keeps images that contain at least one person pixel. The loader caches selected image basenames in its person-list directory; the optional `dataset.person_lists_dir` setting can point to a different cache directory. Prediction images and a separate, unlabeled quantization directory are not filtered by this person-image check.

### Custom datasets

Configure `dataset_name: custom` and set `num_classes` to the number of classes in your masks. Custom masks are not remapped or filtered: encode classes as integer IDs from `0` to `num_classes - 1`. Reserve `255` for ignored pixels.

For example, a three-class dataset could use:

```text
datasets/my_segmentation/
├── images/
│   ├── train/
│   └── val/
└── masks/
    ├── train/
    └── val/
```

```yaml
dataset:
  dataset_name: custom
  num_classes: 3
  train_images_path: ./datasets/my_segmentation/images/train
  train_annotations_path: ./datasets/my_segmentation/masks/train
  val_images_path: ./datasets/my_segmentation/images/val
  val_annotations_path: ./datasets/my_segmentation/masks/val
  num_workers: 4
```

Set `model.pretrained: false` if there is no compatible pretrained segmentation checkpoint for the custom class set. See the [PyTorch model guide](models_torch.md) for checkpoint details and the [training guide](training_torch.md) for a complete training configuration.

## Dataset directories and file pairing

The PyTorch loader reads image and annotation directories and pairs files by basename (the filename without its extension). For example, `images/train/scene_01.jpg` is paired with `masks/train/scene_01.png`. Images can be JPG, JPEG, PNG, or BMP; annotations can be PNG or JPG. Every labeled image must have a matching mask with the same basename.

Unlike the TensorFlow loader, the PyTorch loader does not use `train_files_path`, `val_files_path`, or other split-list files. It discovers supported files in the configured directories and sorts them by filename.

## Paths by operation

Configure only the paths needed for the operation:

| Operation | Dataset paths |
|---|---|
| Training | `train_images_path`, `train_annotations_path`; provide `val_images_path` and `val_annotations_path` for validation. |
| Validation | `val_images_path`, `val_annotations_path`. |
| Test | `test_images_path`, `test_annotations_path`. If test paths are not set, the wrapper reuses the validation loader when available. |
| Quantization | `quantization_path` (images only). If it is not set, the loader uses the training images. |
| Prediction | `prediction_path` (images only; masks are not required). |

The image directories and annotation directories can be different for each split. A common configuration with separate calibration and prediction folders is:

```yaml
dataset:
  dataset_name: custom
  num_classes: 3
  train_images_path: ./datasets/my_segmentation/images/train
  train_annotations_path: ./datasets/my_segmentation/masks/train
  val_images_path: ./datasets/my_segmentation/images/val
  val_annotations_path: ./datasets/my_segmentation/masks/val
  test_images_path: ./datasets/my_segmentation/images/test
  test_annotations_path: ./datasets/my_segmentation/masks/test
  quantization_path: ./datasets/my_segmentation/images/calibration
  prediction_path: ./datasets/my_segmentation/images/predict
  quantization_split: 0.1
  num_workers: 4
```

The dataset name used to load and map the current data is independent of `model.pretrained_dataset_name`, which selects the task-specific checkpoint. See the [training guide](training_torch.md), [model guide](models_torch.md), [evaluation guide](evaluation.md), and [quantization guide](quantization.md) for the corresponding workflows.