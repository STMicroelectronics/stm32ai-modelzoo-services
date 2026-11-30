# Semantic Segmentation STM32 model training

This readme shows how to train from scratch or apply transfer learning on a semantic segmentation model.
As an example we will demonstrate the workflow on the [COCO 2017 Pascal VOC 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) segmentation dataset.


## 1. Prepare the dataset

The dataset should be structured to include directories for the images and their corresponding segmentation masks, as well as lists of filenames for training and validation. The directory tree for the dataset is outlined below:

```bash
dataset_root_directory/
   Images/
      image_1.jpg
      image_2.jpg
      ...
   Segmentation_masks/
      mask_1.png
      mask_2.png
      ...
   Image_sets/
      train.txt
      val.txt
```

A directory contains all the images used for training, validation, and testing, and another one holds the segmentation masks corresponding to the images and the last one is for text files like `train.txt` and `val.txt` which list the filenames of images that are included in the training and validation sets, respectively.

**Please ensure that segmentation masks contain integer class IDs from `0` to `num_classes - 1`, in the same order as the `class_names` list. Each ID identifies the corresponding class for those pixels.**

## 2. Create your training configuration file
### 2.1 Overview

All the proposed services like the training of the model are driven by a configuration file written in the YAML language.

For training, the configuration file should include at least the following sections:

- `general`, describes your project, including your project name, etc.
- `operation_mode`, describes the service or chained services to be used.
- `model`, defines the model architecture or the external model file.
- `dataset`, describes the dataset you are using, including directory paths, class names, etc.
- `preprocessing`, specifies the methods you want to use for rescaling and resizing the images. 
- `data_augmentation`, lists augmentation operations.
- `training`, specifies your training setup, including batch size, number of epochs, optimizer, callbacks, etc.
- `mlflow`, specifies the folder to save MLFlow logs.
- `hydra`, specifies the folder to save Hydra logs.

This tutorial only describes the settings needed to train a model. In the first part, we describe basic settings.
At the end of this readme, you can also find more advanced settings and callbacks supported.

### 2.2 General settings

The first section of the configuration file is the `general` section that provides information about your project.

```yaml
general:
  project_name: segmentation 
  logs_dir: logs
  saved_models_dir: saved_models
  gpu_memory_limit: 12
  global_seed: 127
  display_figures: False
```

The `logs_dir` attribute is the name of the directory where the MLFlow and TensorBoard files are saved. The `saved_models_dir` attribute is the name of the directory where trained models are saved. These two directories are located under the top level "hydra" directory (please see [chapter 2.8](#2-8) for hydra informations).

The `gpu_memory_limit` attribute sets an upper limit in GBytes on the amount of GPU memory TensorFlow may use. If omitted, the default limit is 4 GB. If you have several GPUs, be aware that the limit is only set on logical GPU 0.

The `global_seed` attribute seeds the Python, NumPy, and TensorFlow random generators at the beginning of the main script. It is optional and defaults to `123`. Set it to `None` if you do not want the random generators seeded (not recommended because results may be less reproducible).

Set `deterministic_ops: True` to ask TensorFlow to use deterministic operations during training. This can improve repeatability when the same operations run with the same inputs on the same hardware, but may increase runtime. It does not guarantee identical results across different hardware, and some operations may not support deterministic execution.


### 2.3 Model section

The `model` section defines all parameters related to the model architecture and selection for training.

**Parameters:**
- `model_type`: The only supported value for now is `deeplab`.
- `model_name`: The name of the registered model you want to use. Available options are:
  - `st_deeplabv3_mnv2_a050_s16_asppv2`
  - `st_deeplabv3_rn50v1_s16_asppv2`
  - `deeplabv3_mnv2_a050_s16_asppv1`
  - `deeplabv3_rn50v1_s16_asppv1`
- `input_shape`: The expected input dimensions for the model, typically in the format `(height, width, channels)`.
- `model_path`: Use this to provide a path to a pre-trained or custom model file if you want to train from your own checkpoint, do transfer learning, or fine-tune a model. This is not for selecting a built-in model, but for starting from a specific saved model.

**Example:**
```yaml
model:
  model_type: deeplab
  model_name: st_deeplabv3_mnv2_a050_s16_asppv2
  input_shape: (416, 416, 3)

  # model_path: ./path/to/your_model.keras
```

**Registered Models:**
- The following models are currently registered and available for direct selection:
  - `st_deeplabv3_mnv2_a050_s16_asppv2`
  - `st_deeplabv3_rn50v1_s16_asppv2`
  - `deeplabv3_mnv2_a050_s16_asppv1`
  - `deeplabv3_rn50v1_s16_asppv1`
- You can also register your own custom models by following the instructions in the wrapper code (`tf/wrappers/models/custom_models/models.py`).

**Registered Model Name Format Explanation:**

Registered model names encode key architectural parameters. For example:

- `st_deeplabv3_rn50v1_s16_asppv2`
  - `st_deeplabv3`: Model architecture (DeepLabV3, ST variant)
  - `rn50v1`: Backbone (ResNet-50, version 1)
  - `s16`: Output stride (16)
  - `asppv2`: ASPP version 2

Each part of the name helps you identify the model’s backbone, configuration, and special features.

### 2.4 Dataset specification

Information about the dataset you want use is provided in the `dataset` section of the configuration file, as shown in the YAML code below.
State machine below describes the rules to follow when handling dataset path for the training.
<div align="center" style="width:50%; margin: auto;">

![plot](../img/state_machine_training.JPG)
</div>

```yaml
dataset:
  dataset_name: coco_voc
  dataset_subsetname: person
  class_names: ["background", "person"]

  train_images_path: ./datasets/person_COCO2017_VOC2012/JPEGImages
  train_annotations_path: ./datasets/person_COCO2017_VOC2012/SegmentationClassAug
  train_files_path: ./datasets/person_COCO2017_VOC2012/ImageSets/Segmentation/trainaug.txt
  val_images_path: ./datasets/person_COCO2017_VOC2012/JPEGImages
  val_annotations_path: ./datasets/person_COCO2017_VOC2012/SegmentationClassAug
  val_files_path: ./datasets/person_COCO2017_VOC2012/ImageSets/Segmentation/val.txt

  test_images_path:                                 # Path to test JPEG images
  test_annotations_path:                         # Path to test masks files
  test_files_path:             # Path to file listing the 

```

Use `dataset_name` for the base dataset and, when applicable, `dataset_subsetname` for the selected subset. For the person subset of the combined COCO 2017 and Pascal VOC 2012 dataset, set `dataset_name: coco_voc` and `dataset_subsetname: person`, as shown above. The `class_names` attribute specifies the output classes and their ID order. If it is absent, use `classes_file_path` to point to a text file containing one class name per line.

The `train_images_path` specifies the directory path to the training images, the `train_annotations_path` points to the location of the segmentation masks corresponding to the training images and `train_files_path` indicates the file that contains the list of image filenames used for training.

The `val_images_path` is designated for the directory containing the validation images, the `val_annotations_path` directs to the segmentation masks associated with these validation images, while the `val_files_path` provides the location of the file listing the image filenames to be used for validation purposes.

If the validation image and annotation paths are not supplied but `val_files_path` is set, the validation IDs are loaded from the training image and annotation directories. If no validation file list or separate validation paths are provided, the training set is split randomly: by default, 80% is used for training and 20% for validation. Set `validation_split` to change the validation fraction (between 0 and 1).

The TensorFlow loader expects bare image IDs in the train/validation file lists (one ID per line); it appends `.jpg` for images and `.png` for masks.

For testing, the `test_images_path`, `test_annotations_path`, and `test_files_path` keys are present but not populated with paths. These would typically specify the directory for test images, the directory for the corresponding segmentation masks, and the file with the list of test image filenames, respectively. The absence of values suggests that the validation set is used as the test set.


### 2.5 Dataset preprocessing

The images from the dataset need to be preprocessed before they are presented to the network. This includes rescaling and resizing, as illustrated in the YAML code below.

```yaml
preprocessing:
   rescaling: {scale : 1/127.5, offset : -1}
   resizing: {interpolation: bilinear, 
               aspect_ratio: "fit"}
   color_mode: rgb
```

The pixels of the input images are in the interval [0, 255], that is UINT8. If you set `scale` to 1./255 and `offset` to 0, they will be rescaled to the interval [0.0, 1.0]. If you set *scale* to 1/127.5 and *offset* to -1, they will be rescaled to the interval [-1.0, 1.0].

The `resizing` attribute specifies the image resizing methods you want to use:
- The value of `interpolation` must be one of *{"bilinear", "nearest", "bicubic", "area", "lanczos3", "lanczos5", "gaussian", "mitchellcubic"}*.
- The value of `aspect_ratio` must be either *"fit"* or *"crop"*. If you set it to *"fit"*, the resized images will be distorted if original aspect ratio is not the same as in the resizing size. If you set it to *"crop"*, images will be cropped as necessary to preserve the aspect ratio.

The parser accepts `grayscale`, `rgb`, or `rgba`; the TensorFlow dataset loader currently decodes images as one-channel grayscale or three-channel RGB, so use `rgb` for normal color-image training.

### 2.6 Data augmentation

Data augmentation is an effective technique to reduce the overfit of a model when the dataset is too small or the semantic segmentation problem to solve is too easy for the model.

The data augmentation functions to apply to the input images are specified in the `data_augmentation` section of the configuration file file as illustrated in the YAML code below.

```yaml
data_augmentation:   
  random_contrast:
    factor: 0.4
    change_rate: 1.0
  random_posterize:
    bits: (4, 8)
    change_rate: 0.025
  random_brightness:
    factor: 0.05
    change_rate: 1.0
```

The data augmentation functions with their parameter settings are applied to the input images in their order of appearance in the configuration file. 
Refer to the [TensorFlow data augmentation page](data_augmentation_tf.md) for available functions and arguments.

### 2.7 Training section

The training setup is described in the `training` section of the configuration file, as illustrated in the example below.

```yaml
training:
  dropout: 0.6
  batch_size: 16
  epochs: 1
  optimizer:
    Adam:
      learning_rate: 0.005
  callbacks:          # Optional section
    ReduceLROnPlateau:
      monitor: val_accuracy
      mode: max
      factor: 0.5
      patience: 40
      min_lr: 1.0e-05
    EarlyStopping:
      monitor: val_accuracy
      mode: max
      restore_best_weights: true
      patience: 60
```

The `batch_size`, `epochs` and `optimizer` attributes are mandatory. All the others are optional.

The `dropout` attribute only makes sense if your model includes a dropout layer. 

All the Tensorflow optimizers can be used in the `optimizer` subsection. All the Tensorflow callbacks can be used in the `callbacks` subsection, except the ModelCheckpoint and TensorBoard callbacks that are built-in and can't be redefined.

A number of learning rate schedulers are provided with the Model Zoo as custom callbacks. The YAML code below shows how to use the LRCosineDecay scheduler that implements a cosine decay function.

```yaml
training:
   batch_size: 64
   epochs: 400
   optimizer: Adam
   callbacks:
      LRCosineDecay:
         initial_learning_rate: 0.01
         decay_steps: 170
         alpha: 0.001
```
Refer to [Appendix A: Learning rate schedulers](#A) for a list of the available learning rate schedulers.

### 2.8 Hydra and MLflow settings

The `mlflow` section is required. A user-supplied `hydra` section is optional; when provided, it can configure the directory and naming pattern for experiment outputs. Hydra still creates an output directory for each run. The example below uses a timestamp so each run has a unique directory.

```yaml
hydra:
   run:
      dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

The `mlflow` section is used to specify the location and name of the directory where MLflow files are saved, as shown below:

```yaml
mlflow:
   uri: ./experiments_outputs/mlruns
```

## 3. Train your model

To launch your model training using a real dataset, run the following command from UC folder:
```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```
The trained Keras models are saved in the run's `saved_models/` under directory; use `best_model.keras` for the checkpoint with the best validation loss.
## 4. Visualize training results
### 4.1 Saved results

Hydra creates an experiment directory for each run. Its location is set by `hydra.run.dir` (the example configuration uses `./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}`). With the default `logs_dir: logs` and `saved_models_dir: saved_models`, a TensorFlow training run produces the following structure:

```text
experiments_outputs/<date-and-time>/
├── stm32ai_main.log
├── saved_models/
│   ├── base_model.keras
│   ├── best_model.keras
│   ├── last_model.keras
│   ├── best_weights.weights.h5
│   └── last_weights.weights.h5
├── logs/
│   ├── metrics/
│   │   └── train_metrics.csv
│   └── <TensorBoard event files>
├── Training_curves.png              # when general.display_figures is True
└── .hydra/                           # Hydra configuration and run metadata
```

The directory names can be changed using `general.saved_models_dir`, `general.logs_dir`, and `hydra.run.dir`. The principal artifacts are:

| Artifact | Location | Description |
|:--|:--|:--|
| `base_model.keras` | `saved_models/` | Model after class-count adjustment and before training. |
| `best_model.keras` | `saved_models/` | Model saved with the best validation loss. |
| `last_model.keras` | `saved_models/` | Model saved at the end of training. |
| `best_weights.weights.h5`, `last_weights.weights.h5` | `saved_models/` | Weights corresponding to the best and latest checkpoints. |
| `train_metrics.csv` | `logs/metrics/` | Per-epoch training and validation metrics. |
| TensorBoard event files | `logs/` | TensorBoard summaries, including training metrics and learning rate. |
| `Training_curves.png` | Experiment directory | Training and validation accuracy/loss plots, written when `general.display_figures` is enabled. |
| `stm32ai_main.log` | Experiment directory | Run log, including training runtime and final epoch metrics. |

### 4.2  Run tensorboard

To visualize the training curves logged by TensorBoard, go to the experiment directory and run the following command:

```bash
tensorboard --logdir logs
```

Then open the URL `http://localhost:6006` in your browser.
### 4.3 Run ClearML

ClearML tracking is optional. The Semantic Segmentation entry point initializes a ClearML task when it finds a valid ClearML configuration file; it uses `general.project_name` as the ClearML project name, names the task `semseg_modelzoo_task`, and connects the run configuration.

1. Create an account in the [ClearML Hosted Service](https://app.clear.ml) and create API credentials in your workspace.
2. Configure ClearML on your machine with `clearml-init`, following its prompts for the API and files-server endpoints and credentials. This creates a local ClearML configuration file used by ClearML; keep that file and its credentials out of the repository.
3. Run a training job as usual. When the ClearML configuration is detected, the task and configuration are logged to the ClearML project named by `general.project_name`.

If your environment uses a proxy or a custom certificate authority, configure its certificate correctly. Disabling certificate verification should only be a temporary workaround in a trusted environment.

### 4.4 Run MLFlow

MLflow is an API for logging parameters, code versions, metrics, and artifacts while running machine learning code and for visualizing results.
To view and examine the results of multiple trainings, you can simply access the MLFlow Webapp by running the following command:
```bash
mlflow ui
```
Then open the given IP address in your browser.

## 5. Advanced settings

### 5.1 Training your own model

You may want to train your own model rather than a model from the Model Zoo.

This can be done using the `model_path` attribute in the top-level `model` section to provide the path to the model file to use, as illustrated in the example below:

```yaml
model:
  model_path: <path-to-a-Keras-model-file>    # Path to the model file to use for training

operation_mode: training

dataset:
  dataset_name: <your_dataset_name>
  class_names: [<list_of_class_names>]
  train_images_path: <path_to_training_images>
  train_annotations_path: <path_to_training_masks>
  train_files_path: <path_to_training_filelist>
  validation_split: 0.2

training:
  batch_size: 64
  epochs: 150
  dropout: 0.3
  frozen_layers: (0, -1)
  optimizer:
    Adam:
      learning_rate: 0.001
  callbacks:
    ReduceLROnPlateau:
      monitor: val_loss
      factor: 0.1
      patience: 10
```


The model file must be in Keras format with a '.keras' filename extension.

About the model loaded from the file:
- Any frozen layers in the loaded model will be reset to trainable before training. To freeze specific layers, use the `frozen_layers` attribute.
- An error will occur if you set the `dropout` attribute but the model does not include a dropout layer, or if the model includes a dropout layer but the `dropout` attribute is not set.
- The optimizer state will not be preserved, as the model is recompiled before training.



### 5.2 Transfer learning

Transfer learning is a popular training methodology that is used to take advantage of models trained on large datasets, such as ImageNet. The Model Zoo features that are available to implement transfer training are presented in the next sections.

Transfer learning is a popular training methodology that is used to take advantage of models trained on large datasets, such as ImageNet.
The Model Zoo features that are available to implement transfer training are presented in the next sections.
#### 5.2.1 Using ImageNet pretrained weights

Weights pretrained on ImageNet are available for the MobileNetV2 backbone. To use them, set `pretrained: True` in the top-level `model` section. This selects ImageNet weights for MobileNetV2.

```yaml
model:
  model_name: deeplabv3_mnv2_a050_s16_asppv1
  input_shape: (height, width, channels)
  pretrained: True
```


By default, no pretrained weights are loaded. To make this explicit, set `pretrained: false` or leave the optional setting unset.

#### 5.2.2 Using weights from another model

To use weights from another model, set the `model_path` in the top-level `model` section to the path of your saved model file. The specified model will be loaded for training or fine-tuning.

```yaml
model:
  model_path: <path-to-a-Keras-model-file>
```

You may want to resume a training that you interrupted or that crashed. To resume a training, you first need to choose the experiment you want to restart from. Then, set the `model_path` attribute of the 'model' section to the path to the 'last_model.keras' file of the experiment. 

#### 5.2.3 Freezing layers

By default, all layers are trainable. If you want to freeze some layers, add the optional `frozen_layers` attribute to the `training:` section of your configuration file. The indices of the layers to freeze are specified using Python list/array indexing syntax. Below are some examples.


```yaml
training:
   frozen_layers: (0:-1)    # Freeze all the layers but the last one
   
training:
   frozen_layers: (10:120)   # Freeze layers with indices from 10 to 119

training:
   frozen_layers: (150:)     # Freeze layers from index 150 to the last layer

training:
   frozen_layers: (8, 110:121, -1)  # Freeze layers with index 8, 110 to 120, and the last layer
```

To explicitly indicate that all layers are trainable, add the `frozen_layers` attribute and leave it unset or set to *None*.

#### 5.2.4 Multi-step training

In some cases, better results may be obtained using multiple training steps.

The first training step is generally done with only a few trainable layers, typically the head only. Then, more layers are made trainable in subsequent steps. Other parameters, such as the learning rate, may also be adjusted from one step to another. Therefore, a different configuration file is needed at each step.


The `model_path` attribute in the top-level `model` section should be used for multi-step training. At each step, set `model_path` to the model file produced by the previous step. The newly trained model will be saved automatically according to your configuration.

Assume, for example, that you are doing a 3-step training. Your 3 configurations would look as shown below.

**Training step #1 configuration file (initial training):**

```yaml
model:
  model_type: deeplab
  model_name: st_deeplabv3_mnv2_a050_s16_asppv2
  input_shape: (128, 128, 3)
  pretrained: True
training:
  frozen_layers: (0:-1)
```

**Training step #2 configuration file:**

```yaml
model:
  model_path: ${MODELS_DIR}/step_1.keras
training:
  frozen_layers: (50:)
```

**Training step #3 configuration file:**

```yaml
model:
  model_path: ${MODELS_DIR}/step_2.keras
training:
  frozen_layers: None
```

### 5.3 Creating your own custom model

Custom TensorFlow model support is provided under `semantic_segmentation/tf/src/models` and `semantic_segmentation/tf/wrappers/models/custom_models`. The current custom wrapper does not forward arbitrary configuration arguments to `get_custom_model`, so a custom architecture is not a drop-in equivalent to a built-in model without updating the wrapper and its argument handling.

The example custom model is in `semantic_segmentation/tf/src/models/custom_model.py`. The model is constructed in `get_custom_model()`. Modify it to implement your architecture, and update the custom wrapper and configuration argument handling as needed.

In the provided example, the *get_custom_model()* function takes the following arguments:
- `num_classes`: the number of classes.
- `input_shape`: the input shape of the model.
- `dropout`: the dropout rate if a dropout layer must be included in the model.

When adding new arguments to the *get_custom_model()* function (e.g., `alpha` as a float), ensure you:
- Add them to the function’s signature,
- Update the `prepare_kwargs_for_model` utility to handle the new arguments,
- Include the parameters in your YAML configuration file.

This ensures that your custom arguments are correctly passed from the configuration file to your model implementation.

After updating and validating that argument-forwarding path, select the custom model using a configuration such as:
```yaml

model:
   model_name: custom_model
   alpha: 0.5       # The argument you added to get_custom_model().
   input_shape: (128, 128, 3)
training: 
   dropout: 0.2
```

### 5.4 Train, quantize, benchmark and evaluate your model


If you want to train and quantize a model, you can either launch the training operation mode followed by the quantization operation on the trained model (see the [quantization](quantization.md) documentation for details), or you can use chained services such as [chain_tqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples/chain_tqe_config.yaml) with the command below:
```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tqe_config.yaml
```
This example trains a MobileNetV2 model with ImageNet pre-trained weights, fine-tunes it by retraining the last seven layers except the fifth one (as an example), and quantizes it to 8 bits using a quantization_split (30% in this example) of the training dataset for calibration before evaluating the quantized model.

If you also want to execute a benchmark in addition to training and quantization, it is recommended to launch the chain service called [chain_tqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples/chain_tqeb_config.yaml), which stands for train, quantize, evaluate, benchmark, using the command below:
```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tqeb_config.yaml
```


