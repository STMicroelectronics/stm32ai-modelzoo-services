# How to fine-tune an ST gaze estimation model on your dataset

With ST Model Zoo, you can easily pick an already pretrained model and finetune it on your own dataset for Gaze Estimation.

## 1. Choose an architecture and initialization

A choice of model architectures pretrained on ETH-XGaze dataset can be found in Gaze Estimation documentation.

## 2. Convert your data to the existing loader format

Create separate training and validation directories yourself:

```text
my_gaze_data/
├── train/
│   └── subject0000.h5
└── val/
    └── subject0001.h5
```

Every HDF5 file in both splits needs:

- `face_patch`: `(N, H, W, 3)` **uint8 BGR**, containing prepared face crops.
- `face_gaze`: `(N, 2)` finite floating-point **pitch, yaw radians**; float32 is
  required. Counts and image/label row order must match.

For a converter that already produces paired arrays, this writer enforces the
minimal contract. Call it separately for each chosen subject/session and split;
it does not derive gaze labels or partition the data:

```python
from pathlib import Path
import h5py
import numpy as np


def write_subject(destination, bgr_faces, pitch_yaw_rad):
    images = np.asarray(bgr_faces)
    gaze = np.asarray(pitch_yaw_rad, dtype=np.float32)
    if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
        raise ValueError("Expected uint8 BGR images shaped (N, H, W, 3)")
    if len(images) == 0 or gaze.shape != (len(images), 2):
        raise ValueError("Expected one pitch/yaw pair per image")
    if not np.isfinite(gaze).all():
        raise ValueError("Gaze labels must be finite radians")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "x") as output:
        output.create_dataset("face_patch", data=images)
        output.create_dataset("face_gaze", data=gaze)
```

If your source images are RGB, convert their channel order before writing.
If source labels are degrees, convert once with `np.deg2rad` and verify their
axis order and coordinate convention. Cropping faces alone is not a substitute
for the geometric image/gaze normalization needed by your acquisition setup.
Keep subjects or recording sessions separate between train and validation.

Keep `dataset_name: ethxgaze` to select the registered loader for this compatible
custom data. There is no NPZ loader or automatic splitter. An optional existing
subject-selection manifest must list your actual filenames; otherwise all split
HDF5 files are selected. Training requires at least one full batch because the
last incomplete training batch is dropped. Validation must be nonempty and labeled.
See the [dataset guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/gaze_estimation_docs/datasets.md) for the full contract.


## 3. Finetune the model on my dataset

To retrain the model we edit the user_config.yaml and the stm32ai_main.py python script (both found in the UC folder).

In this example, we retrain our ST ResNet Micro model with an input size of (224x224x3) pretrained on a large public dataset imagenet, with our data.

Here, we used the ETH-XGaze gaze estimation dataset. 

You can use any dataset of the same ETH-XGaze format.

The most important parts here are to define:
- The operation mode to training
- The data paths
- Choose a model, its pretrained weights and input size
- The other training parameters

```yaml
general:
  project_name: gaze_estimation
  saved_models_dir: saved_models
  seed: 42
  display_figures: false

operation_mode: training

dataset:
  dataset_name: "ethxgaze"   # options: "ethxgaze"
  data_dir: "/local/data/mz_datasets/gaze_estimation/xgaze_224"  # root containing labeled train/val HDF5 folders
  # The official ETH-XGaze test split is unlabeled and is not used for training.
  train_split: "train"       # HDF5 split folder
  val_split: "val"           # HDF5 split folder
  workers: 8
  worker_seeding: all
  pin_mem: true
  use_multi_epochs_loader: false

preprocessing:
  rescaling: {scale: 1/255, offset: 0}
  resizing:
    interpolation: bilinear
    aspect_ratio: fit
  color_mode: rgb
  normalization:
    mean: [0.485, 0.456, 0.406]
    std: [0.229, 0.224, 0.225]

data_augmentation:
  augmentation_mode: deployment
  shared_hflip_probability: 0.5
  degradation:
    detector_input_size: 128
    crop_from_detector_tensor_probability: 0.25
    box_translation_fraction: 0.04
    box_scale_fraction: 0.08
    min_face_resolution: 96
    max_face_resolution: 160
    blur_probability: 0.20
    blur_sigma_min: 0.10
    blur_sigma_max: 0.90
    brightness_fraction: 0.10
    contrast_fraction: 0.10
    gamma_min: 0.90
    gamma_max: 1.12
    noise_std_max: 0.010
    jpeg_probability: 0.15
    jpeg_quality_min: 70
    jpeg_quality_max: 95

model:
  framework: 'torch'
  model_name: 'st_resnetmicro_actrelu_pt'
  pretrained: true
  pretrained_dataset_name: "imagenet"
  # Provide a local architecture-matching ImageNet checkpoint;
  # leave null only when a matching ImageNet checkpoint is registered.
  model_path: null
  input_shape: [3, 224, 224]

training:
  epochs: 30
  batch_size: 64
  validation_batch_size: 64
  resume_training_from: null

  optimizer:
    opt: 'adamw'
    lr: 0.0001
    weight_decay: 0.0001

  lr_scheduler:
    sched: 'cosine'
    T_max: 30
    eta_min: 0.0

  lambda_geo: 1.0
  lambda_smooth: 0.1
  smooth_beta: 0.1
  grad_clip_norm: 1.0
  early_stopping_patience: 8
  freeze_bn_stats: false
  amp: false
  amp_impl: "native"
  amp_dtype: "float16"
  log_tb: false

mlflow:
  uri: ./experiments_outputs/mlruns

hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}

```

You can also find examples of user_config.yaml for any operation mode [here](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/gaze_estimation/config_file_examples_pt)

## Run the script:

Edit the user_config.yaml then open a terminal (make sure to be in the UC folder). Finally, run the command:
 
 
 

```powershell
python stm32ai_main.py
```
You can also use any .yaml file using command below:
```powershell
python stm32ai_main.py --config-path=path_to_the_folder_of_the_yaml --config-name=name_of_your_yaml_file
```