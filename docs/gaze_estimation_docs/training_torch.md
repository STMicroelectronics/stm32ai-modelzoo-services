# Gaze Estimation model training (PyTorch)

The gaze-estimation training service trains a two-output pitch/yaw regression model using labeled ETH-XGaze face patches. It supports AdamW optimization, cosine learning-rate scheduling, a weighted geometric and SmoothL1 loss, validation-based checkpoint selection, and checkpoint resume.

## 1. Prepare your dataset

Obtain the preprocessed dataset using the instructions in the [official ETH-XGaze repository](https://github.com/xucong-zhang/ETH-XGaze). Prepare the data before launching the services; the gaze-estimation loader does not download or normalize raw camera images for you.

Follow the dataset provider's access and license conditions; the services software license does not grant rights to the face images. The official repository provides preprocessing and evaluation references, not an automatic download performed by this service.

The dataset root should contain the split directories used by your configuration:

```text
xgaze_224/
├── train/
│   ├── subject0000.h5
│   └── ...
├── val/
│   └── ...
├── test/
│   └── ...
├── test_person_specific/
│   └── ...
└── train_test_split.json    # Optional subject-file selection
```

Only the splits needed by the selected service must be present. Set `dataset.data_dir` to this root, not to a split directory.

Each HDF5 file contains the following data:

| Key | Content |
| --- | --- |
| `face_patch` | Required face images with shape `(N, H, W, 3)`, stored as uint8 BGR. The loader converts them to RGB. |
| `face_gaze` | Training and validation labels with shape `(N, 2)`: **pitch, yaw in radians**. |
| `face_head_pose` | Optional head-pose data. The registered gaze models take only an image input. |
| `cam_index`, `frame_index` | Optional sample metadata; each must contain the same number of samples as `face_patch`. |

The presence of gaze and head-pose data must be consistent across files in a split. For official test evaluation, the loader uses the released external reference labels described below, including when HDF5 gaze labels are present.

Prepare separate labeled `train` and `val` HDF5 directories. Images must be preprocessed cropped faces and labels must be `[pitch, yaw]` in radians. No automatic dataset download or train/validation splitting is performed.

## 2. Create your training configuration file

### 2.1 Overview

Start from the [STResNet Micro training configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/gaze_estimation/config_file_examples_pt/training_config_stresnet_micro.yaml). Training examples for the other registered models are in the same [configuration directory](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/gaze_estimation/config_file_examples_pt).


For training, the configuration file should include at least the following sections:
- `operation_mode`, describes the service or chained services to be used
- `general`, describes your project, including project name, directory where to save models, etc.
- `model`, specifies model name, resolution, model configurations etc. 
- `dataset`, describes the dataset you are using, including directory paths, annotations path, class names, preprocessing etc.
- `training`, specifies your training setup, including batch size, number of epochs, optimizer, etc.
- `postprocessing`, parameter refers to the techniques used to refine the output of the model.
- `preprocessing` specifies preprocessing parameters such as scale, offset, mean, standard deviation, resizing method, color model etc. 
- `mlflow`, specifies the folder to save MLFlow logs.
- `hydra`, specifies the folder to save Hydra logs.

This tutorial describes all the settings needed to train a model. 

### 2.2 General settings

The first section of the configuration file is the `general` section that provides information about your project.

```yaml
general:
  project_name: gaze_estimation
  saved_models_dir: saved_models
  seed: 42
  display_figures: false

operation_mode: training
```

- The `project_name` identifies the experiment. 
- The `saved_models_dir` attribute is the name of the directory where the training checkpoints, the exported ONNX model, and the ST_YOLOD TensorBoard logs are saved. It is created in the experiment directory; quantized models are saved separately in `quantized_models/`.
- The `_seed` attribute specifies the value of the seed to use to seed the Python, numpy, and PyTorch random generators at the beginning of the main script. This is an optional attribute, the default value being 123. If you don't want random generators to be seeded, then set `seed` to 'None' (not recommended as this would make training results less reproducible).


### 2.3 Model specification

```yaml
model:
  framework: torch
  model_name: st_resnetmicro_actrelu_pt
  input_shape: [3, 224, 224]
  pretrained: true
  pretrained_dataset_name: imagenet
  model_path: null
```

Select one of the four architectures listed in [models](models.md). 

The `framework` attribute specifies the deep learning framework used for this model. In this example, `'torch'` indicates **PyTorch** is used.  

The `model_name` attribute specifies the exact MobileNetV2 or STResNet variant to use. Available options for gaze estimation models include:
- `mobilenetv2_w035_pt` 
- `st_resnetmicro_actrelu_pt`
- `st_resnetnano_actrelu_pt`
- `st_resnettiny_actrelu_pt`

The `input_shape` attribute defines the expected input tensor dimensions as `[channels, height, width]`. Here, `[3, 224, 224]` corresponds to standard RGB images resized to 224x224 pixels.  

With the settings above, training initializes the backbone from the registered ImageNet checkpoint and initializes the gaze head randomly. You can instead provide an architecture-matching local ImageNet checkpoint, use a complete gaze checkpoint for weights-only initialization, or set `pretrained: false` to train from scratch.

For a complete gaze checkpoint, use `pretrained: true`, `pretrained_dataset_name: ethxgaze`, `model_path` pointing to its trusted PyTorch checkpoint, and `training.resume_training_from: null`. This starts a new optimizer and schedule. An ONNX inference artifact cannot be fine-tuned. See the [fine-tuning walkthrough](../tutorials/how_to_finetune_a_model_zoo_model_on_my_own_dataset_ge.md) or the [custom-model walkthrough](../tutorials/how_to_define_and_train_my_own_model_ge.md) for a new architecture.

### 2.4 Dataset and preprocessing

Information about the dataset you want to use is provided in the `dataset` section of the configuration file, as shown in the YAML code below.

As explained in the [Prepare the dataset](#1-prepare-the-dataset) section, gaze estimation with PyTorch supports ETH-XGaze datasets for MobileNetV2 and STResNet models. The `dataset` section and its attributes are shown in the YAML code below.

```yaml
dataset:
  dataset_name: ethxgaze
  data_dir: /path/to/xgaze_224
  train_split: train
  val_split: val
  workers: 8
  worker_seeding: all
  pin_mem: true
  use_multi_epochs_loader: false

preprocessing:
  rescaling: {scale: 1/255, offset: 0}
  resizing: {interpolation: bilinear, aspect_ratio: fit}
  color_mode: rgb
  normalization:
    mean: [0.485, 0.456, 0.406]
    std: [0.229, 0.224, 0.225]
```

The `dataset_name` attribute selects the data loader: `ethxgaze` for this use case.

The `data_dir` is set to the root directory containing the training, val and test sub-directories. 

The `train_split` is set to the folder containing the HDF5 files for training. 

The `val_split` is set to the folder containing the HDF5 files for validation. 

The `workers` attribute sets number of workers for data management, the more is better but it depends upon the hardware capabilities. For training, we recommend to keep 4 workers. 

Both splits must produce nonempty labeled loaders. Training drops its incomplete last batch. The implemented transforms convert BGR HDF5 images to RGB, resize, convert to tensors, and normalize with the configured mean/std. See [datasets](datasets.md) for the exact preprocessing behavior.

### 2.5 Training parameters

The training setup is described in the training section of the configuration file, as illustrated in the example below:

```yaml
training:
  epochs: 30
  batch_size: 64
  validation_batch_size: 64
  resume_training_from: null
  optimizer:
    opt: adamw
    lr: 0.0001
    weight_decay: 0.0001
  lr_scheduler:
    sched: cosine
    T_max: 30
    eta_min: 0.0
  lambda_geo: 1.0
  lambda_smooth: 0.1
  smooth_beta: 0.1
  grad_clip_norm: 1.0
  early_stopping_patience: 8
  freeze_bn_stats: false
  amp: false
  amp_impl: native
  amp_dtype: float16
  log_tb: false
```

- **Epochs and batches:** `epochs` is the total training epoch limit, including previously completed epochs when resuming. `batch_size` and `validation_batch_size` configure training and validation loaders.
- **Optimizer:** AdamW is the supported optimizer. The learning rate must be positive and weight decay nonnegative; both default to `0.0001` when not otherwise supplied by configuration.
- **Scheduler:** cosine annealing is supported. `T_max` defaults to `epochs`; `eta_min` defaults to zero and must be between zero and the optimizer learning rate. The scheduler advances after each epoch.
- **Loss:** the total loss is `lambda_geo * loss_geo + lambda_smooth * loss_smooth`. `loss_geo` is the mean of `1 - cosine_similarity` between unit gaze vectors, not the angular error in degrees. `loss_smooth` is SmoothL1 on pitch/yaw radians, with `smooth_beta` controlling its transition. Loss weights must be finite and nonnegative, with at least one positive; `smooth_beta` must be positive.
- **Gradient clipping:** `grad_clip_norm` limits gradient norm; zero disables clipping.
- **Early stopping:** training stops after `early_stopping_patience` consecutive epochs without an improvement in validation angular error. The default is eight; it must be positive.
- **Batch normalization:** `freeze_bn_stats: true` keeps BatchNorm modules in evaluation mode during training. It does not freeze all backbone weights.
- **Mixed precision:** `amp: true` enables native float16 PyTorch AMP on CUDA. CPU training runs without AMP. `amp_impl` must be `native` and `amp_dtype` must be `float16`.
- **Logging:** `log_tb: true` writes TensorBoard scalars in the saved-model directory. Training records loss, geometric loss, SmoothL1 loss, and angular error for both training and validation.

The implemented trainer does not use model EMA, teacher-model distillation, or intra-epoch recovery checkpoints. Do not copy unrelated training options from other use cases.

### 2.6 Data augmentation

Without a `data_augmentation` section, training uses clean resize/tensor/normalization transforms. The supplied training examples additionally configure a face-degradation transform to simulate crop translation and scale changes, reduced face resolution, blur, brightness/contrast/gamma variation, noise, and JPEG artifacts. Validation always uses clean transforms.

Use the `data_augmentation.degradation` values from the provided training example to select this specialized face-degradation pipeline. Its configuration identifier is `augmentation_mode: deployment`; this is a **training augmentation identifier only**, not an additional service workflow. The transform requires square RGB inputs, and its gaze input size is derived from `model.input_shape`. Do not add generic augmentation options from another use case unless the gaze transforms consume them.

### 2.7 Experiment output locations

```yaml
mlflow:
  uri: /absolute/path/to/ge_runs/mlruns

hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

The `mlflow` section is required; replace the absolute placeholder with your writable tracking store. Hydra controls the run directory; this timestamp pattern creates a separate directory for each experiment. Use an absolute MLflow URI so later evaluation workflows that change directories continue to use the same store.

## 3. Train your model

After updating the example, run from the `gaze_estimation` directory:

```bash
python stm32ai_main.py --config-path ./config_file_examples_pt/ --config-name training_config_stresnet_micro.yaml
```

The entry point selects CUDA when available and otherwise CPU. After standalone training, it exports the best model to ONNX and evaluates it on the validation loader.

## 4. Resume training

Set `training.resume_training_from` to a trusted saved `last.pth` checkpoint, keep the matching model architecture and training settings, and set `epochs` greater than the number already completed. Resume restores model, optimizer, scheduler, AMP scaler, best validation error, early-stopping state, and saved random-generator state.

When present in the checkpoint configuration, `lambda_geo`, `lambda_smooth`, `smooth_beta`, and `freeze_bn_stats` must match the resumed configuration. A weights-only checkpoint is not a full resume checkpoint; use `model.model_path` and the model initialization settings for that case. Resume does not require the original ImageNet checkpoint to remain available.

## 5. Inspect the training results

Under the run's `general.saved_models_dir`, the trainer saves:

- `last.pth`: the checkpoint after the latest completed epoch.
- `best.pth`: the checkpoint with the lowest finite validation angular error.
- `summary.csv`: per-epoch training/validation loss components, angular error, and learning rate.
- `args.yaml`: the run configuration.
- The exported best-model ONNX file and, when enabled, TensorBoard event files.

Angular error is reported in degrees and is minimized. The post-training evaluation also writes its metrics to `stm32ai_main.log` and MLflow; see [evaluation](evaluation.md).

For combined workflows, [chain_tqe_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/gaze_estimation/config_file_examples_pt/chain_tqe_config.yaml) trains, evaluates, quantizes, and evaluates the quantized model. [chain_tqeb_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/gaze_estimation/config_file_examples_pt/chain_tqeb_config.yaml) additionally benchmarks it. These chains require calibration settings and a configured evaluation split; official test splits also require external references.

Enable `training.log_tb: true` to inspect epoch scalars with TensorBoard; event files are placed directly in the saved-model directory. The epoch history is in `summary.csv`, while the post-training evaluation metrics are in MLflow.

Before reporting a model, evaluate the best checkpoint's ONNX export on a held-out split, preserve its preprocessing and run configuration, and [compare quantized accuracy](../tutorials/how_to_compare_the_accuracy_after_quantization_of_my_model_ge.md) if INT8 is your target. A short training smoke test only verifies the workflow; it does not demonstrate convergence.
