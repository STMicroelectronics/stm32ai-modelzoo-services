# Semantic Segmentation Model Training (PyTorch)

This guide covers training the PyTorch semantic-segmentation models with the service's YAML configuration. The currently registered training models and their checkpoint options are listed in [model_torch.md](models_torch.md).

## 1. Prepare the dataset

The PyTorch segmentation loader supports `cocostuff`, `cocostuff_person`, and `custom`. For each labeled split, provide one image directory and one annotation directory. Image and mask filenames must have the same stem; the loader pairs them by filename. Images may be JPG, JPEG, PNG, or BMP, and annotations may be PNG or JPG.

The COCO-Stuff folder layout used by the example configuration is:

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

The annotation images must contain integer class IDs. For `cocostuff`, configure `num_classes: 171`; void labels are ignored by the training loss. For `cocostuff_person`, the loader maps person to class 1, other valid COCO-Stuff classes to background class 0, and void labels to the ignore value.

The loader uses the paths in `train_images_path` and `train_annotations_path` for training, and `val_images_path` and `val_annotations_path` for validation. A validation set is required by the trainers.

For a custom dataset, set `dataset_name: custom` and choose `num_classes` to match the class IDs in your masks. Unlike the COCO-Stuff modes, `custom` does not remap or filter label IDs. Encode classes as `0` through `num_classes - 1`; label `255` is reserved as the ignore value. For example:

```yaml
dataset:
  dataset_name: custom
  num_classes: 3
  class_names: [background, road, vehicle]
  train_images_path: ./datasets/my_segmentation/train/images
  train_annotations_path: ./datasets/my_segmentation/train/masks
  val_images_path: ./datasets/my_segmentation/val/images
  val_annotations_path: ./datasets/my_segmentation/val/masks

model:
  framework: torch
  model_name: stdcv1_pt
  model_type: ""
  input_shape: [3, 320, 320]
  pretrained: false
```

Set `pretrained: false` when the selected model does not have a full segmentation checkpoint for your class set. The model wrapper will still initialize its backbone weights.

## 2. Configure training

Start with one of the supplied PyTorch training configurations:

- [STDCV1 training configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/stdc/training_config.yaml)
- [BiSeNetV2 training configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/bisenet/training_config.yaml)
- [STDCV1 decomposed training configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/stdc/training_config_st_stdc.yaml)

The configuration selects the PyTorch implementation and model, dataset paths, preprocessing, and trainer. A condensed STDC/COCO-Stuff example is:

```yaml
operation_mode: training

general:
  project_name: semantic_segmentation
  saved_models_dir: stdc_cocostuff_pt
  global_seed: 42

model:
  framework: torch
  model_name: stdcv1_pt
  model_type: ""
  input_shape: [3, 320, 320]
  pretrained: true
  pretrained_dataset_name: cocostuff

dataset:
  dataset_name: cocostuff
  num_classes: 171
  train_images_path: ./datasets/coco/images/train2017
  train_annotations_path: ./datasets/coco/annotations/seg_ann/train2017
  val_images_path: ./datasets/coco/images/val2017
  val_annotations_path: ./datasets/coco/annotations/seg_ann/val2017
  num_workers: 4
  scales: [0.75, 2.0]
  eval_scales: [1.0]

preprocessing:
  mean: [0.4696, 0.4464, 0.4071]
  std: [0.2746, 0.2701, 0.2851]
  color_mode: rgb
  rescaling: {scale: 1/127.5, offset: -1}  # shared-config parsing only
  resizing:
    aspect_ratio: fit
    interpolation: bilinear

training:
  trainer_name: stdc_trainer
  batch_size: 12
  epochs: 10
  warmup_epochs: 0.1
  print_interval: 100
  checkpoint_interval: 1
  scheduler:
    type: poly
    power: 0.9
  optimizer:
    learning_rate: 5e-4
    momentum: 0.9
    weight_decay: 0.0001

mlflow:
  uri: ./experiments_outputs/mlruns

hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

### Dataset and preprocessing settings

- `dataset_name` must be `cocostuff`, `cocostuff_person` or `custom`.
- Set `num_classes` to match the selected label mapping: 171 for COCO-Stuff, 2 for the person/background variant or N for custom.
- `num_workers` sets the PyTorch DataLoader worker count.
- Training uses random resized crops based on `scales`, horizontal flips, and color jitter. Validation images are resized to the model's square input size.
- The loader converts images to RGB, converts them to channel-first tensors, scales pixel values to `[0, 1]`, then normalizes each channel using `preprocessing.mean` and `preprocessing.std`.
- Shared `rescaling` and `resizing` entries in some example YAML files are retained for config parsing; the PyTorch dataloader uses `mean` and `std` and its own resize/augmentation transforms.

### Training schedule and trainer options

The supported trainer names are `stdc_trainer` and `bisenet_trainer`. Training is implemented as an iteration loop: the runtime derives the number of iterations from `epochs` and the training DataLoader length. `warmup_epochs` and `checkpoint_interval` are specified in epochs; `print_interval` is specified in iterations.

The trainer configuration is model-specific:

- **STDC** uses a flat optimizer subsection with `learning_rate`, `momentum`, and `weight_decay`; its example uses a polynomial scheduler with `power`.
- **BiSeNetV2** uses an SGD subsection and the warmup polynomial scheduler options shown in its example:

```yaml
training:
  trainer_name: bisenet_trainer
  batch_size: 11
  epochs: 10
  warmup_epochs: 0.1
  print_interval: 100
  checkpoint_interval: 1
  optimizer:
    SGD:
      learning_rate: 5e-4
      momentum: 0.9
      weight_decay: 0.0001
  scheduler:
    name: warmup_poly
    power: 0.9
    warmup_ratio: 0.1
    warmup: exp
```

Use the corresponding example configuration when switching trainers because their optimizer configuration structures differ.

## 3. Run training

From the `semantic_segmentation` service directory, run the configuration for the desired model:

```bash
python stm32ai_main.py --config-path ./config_file_examples_pt/stdc/ --config-name training_config.yaml
```

For BiSeNetV2:

```bash
python stm32ai_main.py --config-path ./config_file_examples_pt/bisenet/ --config-name training_config.yaml
```

## 4. Training outputs

Hydra creates an experiment directory based on the configured `hydra.run.dir`. PyTorch trainers save model state dictionaries under `general.saved_models_dir`:

- Both trainers save `model_final.pth` and periodic `model_iter_*.pth` checkpoints.
- The STDC trainer also saves `model_best.pth` when validation mIoU improves.
- The checkpoints contain model weights, not optimizer or scheduler state.
- After training, the trainer exports an ONNX model for downstream quantization and target workflows.
- The STDC trainer writes `training.log` in the saved-model directory; the main script writes `stm32ai_main.log` in the experiment directory.

There are also other chained services which can do training, quantization, evaluation and bechmarking in a sequnce. Example config [chain_tqeb_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/stdc/chain_tqeb_config.yaml)

For various config examples checkout [Bisenet config examples](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/bisenet) and [STDC config examples](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/stdc)
Checkout [models_torch.md](models_torch.md) for checkpoint and model details.
