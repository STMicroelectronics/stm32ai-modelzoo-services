# Pose Estimation STM32 model training

This guide shows how to train a single pose estimation model (`heatmaps_spe`) from scratch, or apply transfer learning to a model of the zoo, on a custom dataset with the TensorFlow pipeline. The result is a Keras model (`best_model.keras`) that you can then evaluate, quantize, and deploy.

As an example, the guide uses the COCO 2017 single pose dataset, which can be downloaded from the [COCO 2017](https://cocodataset.org/#download) website, and the `st_movenet_lightning_a100_heatmaps` model.

## 1. Prepare the dataset

Training and evaluation need images with label files in the YOLO Darknet pose format, one flat folder per split. To convert COCO, follow the [dataset converter guide](datasets_converter.md). The label format and all `dataset` attributes are described in the [Datasets guide](datasets.md).

## 2. Create your training configuration file

### 2.1 Overview

All the services are driven by a configuration file written in the YAML language. The example [training_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/training_config.yaml) contains all the sections needed for training:

- `general`, optional, describes your project: project name, directories where to save models, etc.
- `operation_mode`, the service or chained services to be used.
- `model`, the model to use: model name or path, model type, input shape, etc.
- `dataset`, the dataset: paths, number of keypoints, etc.
- `preprocessing`, the rescaling and resizing of the images.
- `data_augmentation`, optional, the augmentations applied to the training images.
- `training`, your training setup: batch size, number of epochs, optimizer, callbacks, etc.
- `mlflow` and `hydra`, the folders where the MLflow files and the experiment folders are saved.

The sections you do not edit keep the values of the example. The next sections describe the attributes you are likely to change. If you are new to YAML, see the [YAML syntax appendix](#appendix-a-yaml-syntax).

### 2.2 General settings

```yaml
general:
  project_name: COCO_2017_pose_Demo # Optional, defaults to "<unnamed>".
  logs_dir: logs                    # Optional, defaults to "logs".
  saved_models_dir: saved_models    # Optional, defaults to "saved_models".
  global_seed: 123                  # Optional, defaults to 123.
  deterministic_ops: False          # Optional, defaults to False.
  display_figures: True             # Optional, defaults to True.
  gpu_memory_limit: 8               # Optional. Maximum GPU memory in GBytes that TensorFlow may use.
  num_threads_tflite: 8             # Optional, defaults to 1.
```

- `global_seed` seeds the Python, NumPy, and TensorFlow random generators at the beginning of the run.
- `deterministic_ops` restricts TensorFlow to deterministic operations to make runs reproducible, at the expense of longer run times. If an operation cannot be computed deterministically, a warning is displayed and the attribute is ignored.
- `display_figures` opens the PNG figures created during the run at the end of the `training`, `evaluation`, and chained modes, and the annotated images in the `prediction` mode.
- `gpu_memory_limit` is not set by default: if it is absent, a warning is displayed and the memory usage is not limited. With several GPUs, the limit is only set on the first logical GPU.
- `num_threads_tflite` is only used by the TensorFlow Lite interpreter, so it has no effect on `.keras` or `.onnx` models. It can accelerate the evaluation of `.tflite` models.
- `logs_dir` and `saved_models_dir` are folders of the experiment folder (see [section 4](#4-visualize-training-results)).

### 2.3 Model specification

```yaml
model:
  model_type: heatmaps_spe                         # required; the only type that can be trained
  model_name: st_movenet_lightning_a100_heatmaps   # or model_path, but not both
  # model_path: <path-to-a-.keras-or-.h5-file>
  input_shape: (192, 192, 3)                       # (height, width, channels), required with model_name
  pretrained: True
  final_activation: softmax
```

- `model_name` selects a model that can be built for training: `st_movenet_lightning_a100_heatmaps` (MobileNetV2 backbone with width multiplier 1.0) or `custom_models` (a small convolutional network, for experiments). The pretrained models of the zoo are listed in the [Models guide](models.md). `model_name` and `model_path` cannot be used together.
- `model_path` is the path of a Keras model (`.keras` or `.h5`) with the same `model_type`, to fine-tune your own model. The training pipeline assumes that the model outputs one heatmap per keypoint at one fourth of the input resolution; the number of output channels is adapted to `dataset.keypoints`.
- `pretrained: True` initializes the MobileNetV2 backbone with ImageNet weights. If the zoo provides weights for the same model, the dataset (`dataset_name` and `dataset_subsetname`, for example `custom_coco` and `person_17kpts`), and the input shape (`(192, 192, 3)`, `(224, 224, 3)`, or `(256, 256, 3)`), they are loaded on top. If the number of keypoints is different, all the weights are loaded except those of the output layers. If no weights are available, a warning is displayed and only the ImageNet backbone weights are kept. To start from the zoo weights with your own dataset name, set `model.pretrained_dataset_name` to the dataset of the weights, for example `custom_coco_person_17kpts`. With `pretrained: False`, the training starts from random weights.
- `final_activation` is the activation of the output layer. Set it explicitly: `softmax` is the ST custom 2D softmax used by the zoo models, `sigmoid` is the classical heatmaps activation, and `empty` applies no activation. `custom_models` always uses `sigmoid`.

The loss is fixed to a categorical cross-entropy on the heatmaps, and the metric used by the callbacks is the object keypoint similarity (`oks`, `val_oks`).

### 2.4 Dataset specification

```yaml
dataset:
  dataset_name: custom_coco                      # coco, custom_coco, or custom_dataset
  dataset_subsetname: person_17kpts              # Optional. With dataset_name, selects the pretrained weights.
  keypoints: 17                                  # Number of keypoints per pose
  training_path: <training-set-folder>
  validation_path: <validation-set-folder>       # Optional
  validation_split: 0.1                          # Used when validation_path is not set. Defaults to 0.2.
  test_path: <test-set-folder>                   # Optional
  quantization_split: 0.01                       # Optional
```

- `keypoints` is mandatory and can be any strictly positive integer. The labels must have `5 + 3 x keypoints` values per pose. For a number of keypoints other than 17 or 13, you can also set `flip_indices` (required by `random_flip`), `oks_sigmas`, and `skeleton_connections`: see the [Datasets guide](datasets.md).
- If `validation_path` is not set, `validation_split` of `training_path` is used for validation. The dataset is shuffled with `general.global_seed` before the split.
- The training ends with an evaluation on `test_path`, or on the validation set if there is no test set.
- `quantization_path` and `quantization_split` are used by the chained modes that quantize the trained model: if `quantization_path` is not set, the training set is used, and `quantization_split` limits the fraction of it that is used for calibration.

### 2.5 Dataset preprocessing

```yaml
preprocessing:
  rescaling: { scale: 1/127.5, offset: -1 }
  resizing:
    interpolation: nearest
    aspect_ratio: fit
  color_mode: rgb
```

- Images are rescaled with `Out = scale * In + offset`. Pixel values are in [0, 255]: `scale: 1/255` and `offset: 0` give [0, 1], and `scale: 1/127.5` and `offset: -1` give [-1, 1].
- `interpolation` is one of `bilinear`, `nearest`, `bicubic`, `area`, `lanczos3`, `lanczos5`, `gaussian`, or `mitchellcubic`.
- `aspect_ratio` is `fit` (the images are distorted if their aspect ratio differs from the input) or `padding` (the images are padded with black borders). The labels are adapted accordingly. The dataset loaders do not support `crop`.
- `color_mode` is `grayscale`, `rgb`, or `rgba`.

### 2.6 Data augmentation

The optional `data_augmentation` section lists the functions applied to the training images only, in their order of appearance. Refer to the [data augmentation documentation](../common/data_augmentation.md) for the available functions and their arguments.

```yaml
data_augmentation:
  random_rotation:
    factor: (-0.1,0.1)
    fill_value: -1.
  random_periodic_resizing:
    image_sizes: [[192,192],[224,224],[256,256]]
  random_contrast:
    factor: 0.4
  random_brightness:
    factor: 0.3
  random_flip:
    mode: horizontal
```

Pose Estimation specifics:

- The color functions and the geometric functions (`random_flip`, `random_translation`, `random_rotation`, `random_shear`, `random_zoom`, `random_periodic_resizing`) are supported; the geometric ones also transform the keypoints. `random_crop` is not supported and stops the run.
- `random_flip` exchanges the left and right keypoints. It is only known for 17 and 13 keypoints: for another number of keypoints, set `dataset.flip_indices`, or remove `random_flip`.
- With `random_periodic_resizing`, the training images are loaded at the largest size of `image_sizes` and the input resolution changes every `period` batches (default `10`).

### 2.7 Training setup

```yaml
training:
  batch_size: 16
  epochs: 2
  frozen_layers:                  # Optional. For example (0:-1) makes all layers but the last non-trainable.
  optimizer:
    Adam:
      learning_rate: 0.01
  callbacks:
    ReduceLROnPlateau:
      monitor: val_oks
      mode: max
      factor: 0.25
      min_delta: 0.0001
      patience: 5
    ModelCheckpoint:
      monitor: val_oks
      mode: max
    EarlyStopping:
      monitor: val_oks
      mode: max
      min_delta: 0.0001
      patience: 10
```

- `batch_size`, `epochs`, and `optimizer` are mandatory. All the Keras optimizers can be used. If you pass no argument to the optimizer, you can write it on one line, for example `optimizer: Adam`.
- `frozen_layers` freezes layers using Python-like indices between parentheses, for example `(0:154)` or `(0:-1)`. It is useful for transfer learning.
- `callbacks` is optional. All the Keras callbacks and the Model Zoo [learning rate schedulers](../common/lr_schedulers.md) can be used, but only one learning rate scheduler (including `ReduceLROnPlateau`). `ModelCheckpoint`, `TensorBoard`, and `CSVLogger` are built-in: only `monitor` and `mode` can be set for `ModelCheckpoint`, whose `monitor` must be `loss`, `oks`, `val_loss`, or `val_oks`.
- `dryrun` is an optional number of training steps per epoch, to quickly test a configuration.

### 2.8 Hydra and MLflow settings

The `mlflow` and `hydra` sections must be present. `hydra.run.dir` sets the name of the experiment folder, which is unique for every run, and `mlflow.uri` the folder of the MLflow files:

```yaml
hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}

mlflow:
  uri: ./experiments_outputs/mlruns
```

## 3. Train your model

Run the following command from the `pose_estimation/` folder:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```

You can override any attribute on the command line, for example `training.epochs=100`. The trained Keras model is saved in the `experiments_outputs/<date_time>/saved_models/` folder.

## 4. Visualize training results

### 4.1 Saved results

All the training artifacts are saved in the experiment folder `experiments_outputs/<date_time>/`:

| File | Folder | Contents |
|:-----|:-------|:---------|
| `stm32ai_main.log` | | Log of the run, with the final OKS |
| `best_model.keras`, `last_model.keras` | `saved_models/` | Best and last models of the training |
| `best_weights.weights.h5`, `last_weights.weights.h5` | `saved_models/` | Best and last weights of the training |
| `train_metrics.csv` | `logs/metrics/` | Losses, OKS, and learning rate of every epoch |
| TensorBoard files | `logs/` | Training curves |
| Quantized models | `quantized_models/` | Created by the chained modes that quantize the model |

The folder names `saved_models` and `logs` can be changed with `general.saved_models_dir` and `general.logs_dir`.

### 4.2 Run TensorBoard

To visualize the training curves, go to `experiments_outputs/<date_time>/` and run:

```bash
tensorboard --logdir logs
```

Open the address displayed in your browser, usually `http://localhost:6006`.

### 4.3 Run MLflow

MLflow logs the parameters, metrics, and artifacts of your runs. To compare several runs, go to the `experiments_outputs` folder and run:

```bash
mlflow ui
```

Open the address displayed in your browser. Refer to [MLflow Home](https://mlflow.org/) for more information.

### 4.4 Run ClearML

[ClearML](https://app.clear.ml) logs your experiments too. If a ClearML configuration file is active on your machine, the runs are logged automatically in the project named after `general.project_name`. To configure it once:

1. Sign up for the ClearML hosted service, go to your workspace, and create new credentials.
2. Create a `clearml.conf` file and paste the credentials into it. If you are behind a proxy or use SSL portals, add `verify_certificate = False` to make it work.

```ini
api {
    web_server: https://app.clear.ml
    api_server: https://api.clear.ml
    files_server: https://files.clear.ml
    credentials {
        "access_key" = "YOUR_ACCESS_KEY"
        "secret_key" = "YOUR_SECRET_KEY"
    }
}
```

## 5. Advanced settings

### 5.1 Transfer learning

- **Start from the zoo weights:** use `model_name` and `pretrained: True` as in [section 2.3](#23-model-specification).
- **Fine-tune your own model:** set `model.model_path` to a `.keras` model of the same `model_type`, for example the `best_model.keras` of a previous run.
- **Freeze layers:** set `training.frozen_layers`, for example `(0:-1)` to train only the last layer, then run a second training without it to fine-tune the whole model.

See also [How to fine-tune a model on my own pose estimation dataset](../tutorials/how_to_finetune_a_model_zoo_model_on_my_own_dataset_pe.md) and [How to define and train my own model](../tutorials/how_to_define_and_train_my_own_model_pe.md).

### 5.2 Train, quantize, evaluate, and benchmark your model

Chained services run several steps with a single configuration file:

- [chain_tqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/chain_tqe_config.yaml): train, quantize the trained model, and evaluate the quantized model.
- [chain_tqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/chain_tqeb_config.yaml): the same, followed by the benchmark of the quantized model, which needs the `tools` and `benchmarking` sections.

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tqe_config.yaml
```

The quantization settings are described in the [Quantization guide](quantization.md) and the benchmarking settings in the [Benchmarking guide](benchmarking.md). The evaluations of the trained and of the quantized models are both reported in `stm32ai_main.log`, so you can compare their accuracy. All the artifacts are saved in the same experiment folder, as described in [section 4](#4-visualize-training-results).

## Appendix A: YAML syntax

**Example and terminology:**

```yaml
preprocessing:
   rescaling:
      scale : 1/127.5
      offset : -1
   resizing:
      aspect_ratio: fit
      interpolation: nearest
```

The code consists of nested "key-value" pairs, separated by a colon. Indentation denotes nesting. The specification forbids tabs; use 2 or 3 spaces. In this documentation, "attribute" is used for "key", and "section" for an attribute whose value is a set of nested attributes, such as `preprocessing` above.

**Comments** begin with a pound sign. They can follow an attribute value or take up an entire line.

```yaml
rescaling:
   scale : 1/127.5   # This is a comment.
   # This is also a comment.
   offset : -1
```

**Attributes with no value** can be written in several ways. The value `None` is a Model Zoo extension.

```yaml
attribute_1:
attribute_2: ~
attribute_3: null
attribute_4: None
```

**Strings** can be enclosed in single or double quotes, but quotes are only needed if the string contains YAML special characters.

```yaml
aspect_ratio: fit
aspect_ratio: "fit"      # equivalent
name: "Pepper,_bell"     # quotes required because of the comma
```

**Strings spanning multiple lines** can use the `|` (pipe) character:

```yaml
LearningRateScheduler:
   schedule: |
      lambda epoch, lr:
          (0.0005*epoch + 0.00001) if epoch < 20 else
          (0.01 if epoch < 50 else
          (lr / (1 + 0.0005 * epoch)))
```

**Booleans** can be written `true`/`false` (YAML) or `True`/`False` (Model Zoo extension).

**Numbers and numerical expressions** can be integers, floating-point numbers, or expressions evaluated by the Model Zoo:

```yaml
ReduceLROnPlateau:
   patience: 10    # Integer value
   factor: 0.1     # Floating-point value
   min_lr: 1e-6    # Exponential notation

rescaling:
   scale: 1/127.5  # Numerical expression, evaluated to 0.00784314
   offset: -1
```

**Lists** can be written on one line or on several lines:

```yaml
class_names: [person, hand]

class_names:
- person
- hand
```

**Several attribute-value pairs on one line:**

```yaml
rescaling: { scale: 1/127.5, offset: -1 }
```
