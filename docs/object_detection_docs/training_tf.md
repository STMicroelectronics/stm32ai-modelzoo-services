# Object Detection STM32 model training (TensorFlow)

This guide shows how to train from scratch or apply transfer learning on an object detection model using a custom
dataset.
As an example, we will demonstrate the workflow on the Pascal VOC 2012 dataset, which can be downloaded directly
in [YOLO Darknet TXT](https://roboflow.com/formats/yolo-darknet-txt) format
from [here](https://public.roboflow.com/object-detection/pascal-voc-2012/1/download/darknet).
The `coco` and `voc` annotation formats are also supported; see the [datasets guide](datasets.md).



## 1. Prepare the dataset

After downloading and extracting the dataset files, the dataset directory tree should look as below:

```bash
dataset_directory/
...train/
......train_image_1.jpg
......train_image_1.txt
......train_image_2.jpg
......train_image_2.txt
...val/
......val_image_1.jpg
......val_image_1.txt
......val_image_2.jpg
......val_image_2.txt
```

Please note that the YOLO Darknet format expects one `.txt` label file per image. Images and labels can be in the same folder, as above, or in two separate folders (`train_images_path` and `train_annotations_path`).

## 2. Create your training configuration file
### 2.1 Overview

All the proposed services like the training of the model are driven by a configuration file written in the YAML
language.

For training, the configuration file should include at least the following sections:

- `general`, describes your project, including project name, directory where to save models, etc.
- `model`, describes the model type, the model path, the input shape of the model, etc.
- `operation_mode`, describes the service or chained services to be used
- `dataset`, describes the dataset you are using, including directory paths, class names, etc.
- `preprocessing`, specifies the methods you want to use for rescaling and resizing the images.
- `postprocessing`, parameter refers to the techniques used to refine the output of the model. This can include methods
  such as non-maximum suppression (NMS), which removes overlapping bounding boxes and retains only the most confident
  detections. Other postprocessing techniques may include filtering out detections below a certain confidence threshold,
  or applying additional heuristics to improve the accuracy of the model's predictions. By specifying the appropriate
  postprocessing methods, you can fine-tune the performance of your object detection model and achieve more accurate
  results.
- `training`, specifies your training setup, including batch size, number of epochs, optimizer, callbacks, etc.
- `mlflow`, specifies the folder to save MLFlow logs.
- `hydra`, specifies the folder to save Hydra logs.

This tutorial only describes the settings needed to train a model. In the first part, we describe basic settings.
At the end of this readme, you can also find more advanced settings and callbacks supported.

### 2.2 General settings

The first section of the configuration file is the `general` section that provides information about your project.

```yaml
general:
  project_name: VOC_2012_Demo           # Project name. Optional, defaults to "<unnamed>".
  logs_dir: logs                    # Name of the directory where log files are saved. Optional, defaults to "logs".
  saved_models_dir: saved_models    # Name of the directory where model files are saved. Optional, defaults to "saved_models".
  #  model_path: <file-path>           # Path to a model file.
  global_seed: 123                  # Seed used to seed random generators (an integer). Optional, defaults to 123.
  deterministic_ops: False          # Enable/disable deterministic operations (a boolean). Optional, defaults to False.
  display_figures: True             # Enable/disable the display of figures (training learning curves and confusion matrices).
  # Optional, defaults to True.
  gpu_memory_limit: 16              # Maximum amount of GPU memory in GBytes that TensorFlow may use (an integer).
```

If you want your experiments to be fully reproducible, you need to activate the `deterministic_ops` attribute and set it
to True.
Enabling the `deterministic_ops` attribute will restrict TensorFlow to use only deterministic operations on the device,
but it may lead to a drop in training performance. It should be noted that not all operations in the used version of
TensorFlow can be computed deterministically.
If your case involves any such operation, a warning message will be displayed and the attribute will be ignored.

The `logs_dir` attribute is the name of the directory where the MLFlow and TensorBoard files are saved.

The `saved_models_dir` attribute is the name of the directory where models are saved, which includes the trained model
and the quantized model. These two directories are located under the top level <hydra> directory.

The `global_seed` attribute specifies the value of the seed to use to seed the Python, numpy, and TensorFlow random generators at the beginning of the main script. This is an optional attribute, the default value being 123. If you don't want random generators to be seeded, then set `global_seed` to 'None' (not recommended as this would make training results less reproducible).

The `gpu_memory_limit` attribute sets an upper limit in GBytes on the amount of GPU memory TensorFlow may use. This is an optional attribute with no default value. If it is not present, memory usage is unlimited. If you have several GPUs, be aware that the limit is only set on logical gpu[0].

### 2.3 Model specifications

The `model` section and its attributes are shown below.

```yaml
model:
  model_type: st_yoloxn
  model_name: st_yoloxn_d033_w025
  input_shape: (256, 256, 3)
  #  model_path: <file-path>           # Path to a model file. Cannot be used together with model_name.
```

The `model_path` attribute is used to specify the path to the model file that you want to fine-tune or resume training
from. This parameter is essential for loading the pre-trained weights of the model and continuing the training process.
By providing the path to the model file, you can easily fine-tune the model on a new dataset or resume training from a
previous checkpoint. This allows you to leverage the knowledge learned by the model on a previous task and apply it to a
new problem, saving time and resources in the process.

The `model_type` attribute specifies the type of the model architecture that you want to train, the model family. The `model_name` attribute specifies the exact variant to use within the `model_type` family. It is important to note that only certain models are supported. These models include:

- `yolov8n` : is an advanced object detection model from Ultralytics that builds upon the strengths of its predecessors in the YOLO series. It is designed for real-time object detection, offering high accuracy and speed. YOLOv8 incorporates state-of-the-art techniques such as improved backbone networks, better feature pyramid networks, and advanced anchor-free detection heads, making it highly efficient for various computer vision tasks. Don't hesitate to check the tuto [YOLOv8 quantization tutorial](../../tutorials/scripts/yolov8_quantization/README.md) for more information on Ultralytics Yolov8 model quantization.

- `yolov11n` : is an advanced object detection model from Ultralytics that builds upon the strengths of its predecessors in the YOLO series. It is designed for real-time object detection, offering high accuracy and speed. YOLOv11 incorporates state-of-the-art techniques such as improved backbone networks, better feature pyramid networks, and advanced anchor-free detection heads, making it highly efficient for various computer vision tasks. Don't hesitate to check the tuto [YOLOv8 quantization tutorial](../../tutorials/scripts/yolov8_quantization/README.md) for the quantization of Ultralytics models stored as saved models.

- `yolov5u`: (You Only Look Once version 5 from Ultralytics) is a popular object detection model known for its balance of speed and accuracy. It is part of the YOLO family and is designed to perform real-time object detection. Don't hesitate to check the tuto [YOLOv8 quantization tutorial](../../tutorials/scripts/yolov8_quantization/README.md) for the quantization of Ultralytics models stored as saved models.
 
- `st_yoloxn`: is an advanced object detection model that builds upon the YOLO (You Only Look Once) series, offering significant improvements in performance and flexibility. Unlike its predecessors, YOLOX can adopt an anchor-free approach, which simplifies the model and enhances its accuracy. It also incorporates advanced techniques such as decoupled head structures for classification and localization, and a more efficient training strategy. YOLOX is designed to achieve high accuracy and speed, making it suitable for real-time applications in various computer vision tasks. This ST variant embeds various tuning capabilities from the yaml configuration file.
 
- `st_yololcv1`: This is a lightweight version of the tiny yolo v2 object detection algorithm. It was optimized to work well on embedded devices with limited computational resources.

- `yolov2t`: This is a lightweight version of the YOLO (You Only Look Once) object detection algorithm. It is designed to work well on embedded devices with limited computational resources.

The exhaustive list of `model_type` and corresponding `model_name` is the following: 

|`model_type`           | possible `model_name`| 
|-----------------------|----------------------|
| `yolov8n`             | X         |
| `yolov11n`            | X         |
| `yolo26n`             | X         |
| `yolov5u`             | X         |
| `st_yoloxn`           | `st_yoloxn`, `st_yoloxn_d033_w025`, `st_yoloxn_d100_w025`, `st_yoloxn_d050_w040`        |
| `st_yololcv1`         | `st_yololcv1`|
| `yolov2t`             |  `yolov2t`   |
| `yolov4`              | X            |
| `yolov4t`             | X            |

When no `model_name` attribute is possible, `model_path` is to be used.
It is important to note that each model type has specific requirements in terms of input image size, output size of the
head and/or backbone, and other parameters. Therefore, it is important to choose the appropriate model type for your
specific use case, and to configure the training process accordingly.

### 2.4 Dataset specification

Information about the dataset you want to use is provided in the `dataset` section of the configuration file, as shown in the YAML code below.

```yaml
dataset:
  format: darknet_yolo                                        # darknet_yolo, coco or voc
  dataset_name: darknet_yolo                                  # Dataset name.
  class_names: [ person ]                                     # Names of the classes in the dataset.
  train_images_path: <train-images-directory>                 # Path to the training images.
  train_annotations_path: <train-annotations-directory>       # Path to the training annotations (.txt files for darknet_yolo).
  val_images_path: <validation-images-directory>              # Optional. Remove both val_* paths to use validation_split.
  val_annotations_path: <validation-annotations-directory>
  # validation_split: 0.2                                     # Training/validation sets split ratio. Used when no val_* path is defined.
  test_images_path: <test-images-directory>                   # Optional. Evaluation set used after training and quantization.
  test_annotations_path: <test-annotations-directory>
  quantization_path: <quantization-set-root-directory>        # Optional. Images used to calibrate the quantization.
  quantization_split:                                         # Optional. Fraction of the quantization set to use.
  seed: 123                                                   # Random generator seed used when splitting a dataset.
```

For the `coco` and `voc` formats, the attributes to set are different (for example, `train_split` for Pascal VOC). They are listed per `(dataset_name, format)` in the [datasets guide](datasets.md).

The state machine below describes the rules to follow when handling dataset paths for the training.
<div align="center" style="width:50%; margin: auto;">

![plot](../img/state_machine_training.JPG)
</div>

If a validation set path is not provided, the available data under the train_images_path/train_annotations_path directories is automatically split into a training set and a validation set. By default, the split ratio is 80:20, with 80% of the data used for training and 20% used for validation. However, you can customize the split ratio by specifying the percentage to be used for the validation set in the `validation_split` parameter. This allows you to adjust the size of the validation set based on the size of your dataset and the level of accuracy you want to achieve.

It is important to note that having a validation set is crucial for evaluating the performance of your model during training and preventing overfitting.

If a `test_images_path` and `test_annotations_path` are not provided to evaluate the model accuracy after training and quantization, the validation set is used as the test set by default. This means that the model's performance on the validation set during training will serve as an estimate of its accuracy on unseen data. However, it is generally recommended to use a separate test set to evaluate the model's performance after training and quantization, as this provides a more reliable estimate of its accuracy on new data. Using a separate test set also helps to ensure that the model has not overfit to the validation set during training.

### 2.5 Dataset preprocessing

The images from the dataset need to be preprocessed before they are presented to the network. This includes rescaling
and resizing, as illustrated in the YAML code below.

```yaml
preprocessing:
  rescaling:
    # Image rescaling parameters
    scale: 1/127.5
    offset: -1
  resizing:
    # Image resizing parameters
    interpolation: nearest
    aspect_ratio: fit
  color_mode: rgb
```

The pixels of the input images are in the interval [0, 255], that is UINT8. If you set `scale` to 1./255 and `offset` to
0, they will be rescaled to the interval [0.0, 1.0]. If you set *scale* to 1/127.5 and *offset* to -1, they will be
rescaled to the interval [-1.0, 1.0].

The `resizing` attribute specifies the image resizing methods you want to use:

- The value of `interpolation` must be one of *{"bilinear", "nearest", "bicubic", "area", "lanczos3", "lanczos5", "gaussian", "mitchellcubic"}*.
- The value of `aspect_ratio` must be one of *"fit"*, *"crop"* or *"padding"*. If you set it to *"fit"*, the resized images will be distorted if their original aspect ratio is not the same as the resizing size. With *"crop"* or *"padding"*, the image is not stretched: it is center-cropped or padded with black pixels to the resizing size (`resize_with_crop_or_pad`). Check the aspect ratios supported by your deployment target in the [deployment guide](deployment.md).

The `color_mode` attribute must be one of "*grayscale*", "*rgb*" or "*rgba*".

When you define the preprocessing parameter in the configuration file, the annotation file for the object detection
dataset will be automatically modified during preprocessing to ensure that it is aligned with the preprocessed images.
This typically involves updating the bounding box coordinates to reflect any resizing or cropping that was performed
during preprocessing.

This automatic modification of the annotations file is an important step in preparing
the dataset for object detection, as it ensures that the annotations accurately reflect the preprocessed images and
enables the model to learn from the annotated data.

### 2.6 Data augmentation

Data augmentation is a crucial technique for improving the performance of object detection models, especially when the
dataset is too small. The data_augmentation section of the configuration file specifies the data augmentation functions
to be applied to the input images, such as rotation, shearing, translation, flipping, and blurring. Each function can be
customized with specific parameter settings to control the degree and type of augmentation applied to the input images.

It is important to note that the annotation files will also be modified during data
augmentation to ensure that it is aligned with the augmented images. This typically involves updating the bounding box
coordinates to reflect any transformations or modifications that were performed during data augmentation. Ensuring that
the annotations file accurately reflects the augmented images is crucial for training the object detection model and
evaluating its performance.

The data augmentation functions to apply to the input images are specified in the `data_augmentation` section of the
configuration file as illustrated in the YAML code below.

```yaml
data_augmentation:
  random_contrast:
    factor: 0.4
  random_brightness:
    factor: 0.3
  random_flip:
    mode: horizontal
  random_translation:
    width_factor: 0.15
    height_factor: 0.15
    fill_mode: reflect
    interpolation: nearest
  random_rotation:
    factor: 0.02
    fill_mode: reflect
    interpolation: nearest
  random_crop:
    crop_center_x: (0.25, 0.75)
    crop_center_y: (0.25, 0.75)
    crop_width: (0.6, 0.9)
    crop_height: (0.6, 0.9)
    change_rate: 0.9
```

The data augmentation functions with their parameter settings are applied to the input images in their order of appearance in the configuration file. Refer to the [data augmentation documentation](../common/data_augmentation.md) for more information about the available functions and their arguments.

A script called *test_data_augment.py* is available in the **object_detection/tf/src/training/data_augmentation** directory. This script reads your configuration file, picks some images from the dataset, applies the data augmentation functions you specified to the images, and displays before/after images side by side. We strongly encourage you to run this script to develop your data augmentation and make sure that it is neither too aggressive nor too weak.

When applying data augmentation for object detection, it is important to take into account both the augmentation of the
input images and the modification of the annotations file to ensure that the model is trained on accurate and
representative data.

### 2.7 Apply post-processing

Apply post-processing by modifying the **postprocessing** parameters in **[user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/user_config.yaml)** as follows:

- `confidence_thresh` - A *float* between 0.0 and 1.0, the score threshold to filter detections.
- `NMS_thresh` - A *float* between 0.0 and 1.0, NMS threshold to filter and reduce overlapped boxes.
- `IoU_eval_thresh` - A *float* between 0.0 and 1.0, IoU threshold to calculate TP and FP.
- `max_detection_boxes` - An *integer*, the maximum number of bounding boxes retained after post-processing.

Keep the values of the example configuration files unless you have a reason to change them.

### 2.8 Loading a model

Information about the model you want to train is provided in the `model` section of the configuration file.

The YAML code below shows how you can use a `st_yoloxn` model from the Model Zoo.

```yaml
model:
  model_type: st_yoloxn
  model_name: st_yoloxn_d033_w025
  input_shape: (256, 256, 3)
  pretrained: True
dataset:
  dataset_name: coco
  dataset_subsetname: person
  class_names: [person]
```

The `pretrained` attribute is set to "True", which indicates that you want to load the weights pretrained on the dataset named by `dataset_name` and `dataset_subsetname` (here COCO person) and do a *transfer learning* type of training. The closest available input size is used. The weights are loaded only if your number of classes matches the pretrained model; otherwise, a warning is displayed and the training starts from randomly initialized weights.

If `pretrained` is omitted or set to "False", no pretrained weights are loaded in the model and the training starts *from scratch*, i.e., from randomly initialized weights.

### 2.9 Training setup

The training setup is described in the `training` section of the configuration file, as illustrated in the example
below.

```yaml
training:
  batch_size: 64
  epochs: 150
  dropout:
  frozen_layers: (0, -1)   # Make all layers non-trainable except the last one
  optimizer:
    # Use Keras Adam optimizer with initial LR set to 0.001             
    Adam:
      learning_rate: 0.001
  callbacks:
    # Use Keras ReduceLROnPlateau learning rate scheduler             
    ReduceLROnPlateau:
      monitor: val_loss
      factor: 0.1
      patience: 10
    # Use Keras EarlyStopping to stop training and not overfit
    EarlyStopping:
      monitor: val_loss
      mode: min
      restore_best_weights: true
      patience: 60
```

The `batch_size`, `epochs` and `optimizer` attributes are mandatory. All the others are optional.

The `dropout` attribute only makes sense if your model includes a dropout layer.

All the TensorFlow optimizers can be used in the `optimizer` subsection. All the TensorFlow callbacks can be used in the `callbacks` subsection, except the ModelCheckpoint and TensorBoard callbacks that are built-in and can't be redefined.

A number of learning rate schedulers are provided with the Model Zoo as custom callbacks, for example `LRWarmupCosineDecay` used in [training_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/training_config.yaml). They are described in the [learning rate schedulers documentation](../common/lr_schedulers.md).


### 2.10 Hydra and MLflow settings

The `mlflow` and `hydra` sections must always be present in the YAML configuration file. The `hydra` section can be used
to specify the name of the directory where experiment directories are saved and/or the pattern used to name experiment
directories. With the YAML code below, every time you run the Model Zoo, an experiment directory is created that
contains all the directories and files created during the run. The names of experiment directories are all unique as
they are based on the date and time of the run.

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

To launch your model training using a real dataset, run the following command from the `object_detection/` folder:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config_darknet_yolo.yaml
```

The trained .keras model can be found in the corresponding **experiments_outputs/** folder.

## 4. Visualize training results
### 4.1 Saved results

All training and evaluation artifacts are saved under the current experiment directory **experiments_outputs/\<date-and-time\>**.

### 4.2 Run TensorBoard

To visualize the training curves logged by TensorBoard, go to **experiments_outputs/\<date-and-time\>** and run the following command:

```bash
tensorboard --logdir logs
```

And open the URL `http://localhost:6006` in your browser.

### 4.3 Run MLflow

MLflow is an API for logging parameters, code versions, metrics, and artifacts while running machine learning code and
for visualizing results.
To view and examine the results of multiple trainings, you can simply access the MLFlow Webapp by running the following
command from the **experiments_outputs** directory:

```bash
mlflow ui
```

And open the given IP address in your browser.

## 5. Advanced settings
### 5.1 Resuming a training

You may want to resume a training that you interrupted or that crashed.

When running a training, the model is saved at the end of each epoch in the **'saved_models'** directory that is under the experiment directory. The model file is named 'last_model.keras'.

To resume a training, you first need to choose the experiment you want to restart from. Then, set the `model_path` attribute of the 'model' section to the path to the 'last_model.keras' file of the experiment, as in [training_resume_from_last_model_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/training_resume_from_last_model_config.yaml). An example is shown below.


```yaml
operation_mode: training
model:
  model_type: st_yoloxn
  model_path: <path to the 'last_model.keras' file of the interrupted/crashed training>
dataset:
  format: darknet_yolo
  class_names: [person]
  train_images_path: <training-images-directory>
  train_annotations_path: <training-annotations-directory>
  validation_split: 0.2

training:
  batch_size: 64
  epochs: 150      # The number of epochs can be changed for resuming.
  optimizer:
    Adam:
      learning_rate: 0.001
  callbacks:
    ReduceLROnPlateau:
      monitor: val_loss
      factor: 0.1
      patience: 10

```

The configuration file of the training you are resuming should be reused as is, the only exception being the number of
epochs. If you make changes to the dropout rate, the frozen layers or the optimizer, they will be ignored and the
original settings will be kept. Changes made to the batch size or the callback section will be taken into account.
However, they may lead to unexpected results.

### 5.2 Train, quantize, benchmark, and evaluate your models

In case you want to train and quantize a model, you can either launch the training operation mode followed by the quantization operation on the trained model (please refer to the [quantization](quantization.md) documentation that describes in detail the quantization part) or you can use chained services like launching [chain_tqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/chain_tqe_config.yaml) example with the command below:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tqe_config.yaml
```

This specific example trains a ST YOLO LC v1 (`st_yololcv1`) model for 2 epochs, quantizes it to 8-bits using `quantization_split` (5% in this example) of the quantization set for calibration, and evaluates the quantized model.

In case you also want to execute a benchmark on top of training and quantize services, it is recommended to launch the chain service called [chain_tqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/chain_tqeb_config.yaml) that stands for train, quantize, evaluate, benchmark like the example with the command below:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tqeb_config.yaml
```

This specific example trains a `yolov2t` model for 2 epochs, quantizes it to 8-bits using `quantization_split` (5% in this example) of the quantization set for calibration, evaluates the quantized model, and benchmarks it on the STM32H747I-DISCO board using the ST Edge AI Model Bench.

## 6. Run and visualize chained services

### 6.1 Run the object detection chained service

After updating [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/user_config.yaml), run:

```bash
python stm32ai_main.py
```

You can also pass YAML attributes directly from the command line, for example:

```bash
python stm32ai_main.py operation_mode='chain_tqeb'
```

### 6.2 Visualize chained service results

Each run creates an experiment directory under `object_detection/experiments_outputs` with a timestamp-based name (`%Y_%m_%d_%H_%M_%S`). Experiment directories are managed with the [Hydra](https://hydra.cc/) Python package.

Typical structure for a chained run:

```text
experiments_outputs/
   mlruns/
   <date-and-time>/
      stm32ai_main.log
      saved_models/
         best_model.keras
         last_model.keras
      quantized_models/
         quantized_model.tflite
      logs/
      .hydra/
```

Key points:

- `stm32ai_main.log` records execution details and the evaluation results (mean average precision).
- `best_model.keras` is the best model obtained during the training and `last_model.keras` is the model saved at the end of the last epoch. It can be used to resume a training.
- The quantized model is exported in `quantized_models/`.
- The names of the directories, including the naming pattern of experiment directories, can be changed in the configuration file (`general.saved_models_dir`, `general.logs_dir`, `hydra.run.dir`).

### 6.3 Run TensorBoard

From an experiment directory, run:

```bash
tensorboard --logdir logs
```

### 6.4 Run ClearML

ClearML is an open-source tool used for logging and tracking machine learning experiments. If needed, create a `clearml.conf` with your credentials and optional proxy/SSL settings, then run the training or chain again to push results.

1. Sign up for free to the [ClearML Hosted Service](https://app.clear.ml), then go to your ClearML workspace and create new credentials.
2. Create a `clearml.conf` file and paste the credentials into it. If you are behind a proxy or using SSL portals, add `verify_certificate = False` to the configuration:

```ini
api {
    web_server: https://app.clear.ml
    api_server: https://api.clear.ml
    files_server: https://files.clear.ml
    # Add this line if you are behind a proxy or using SSL portals
    verify_certificate = False
    credentials {
        "access_key" = "YOUR_ACCESS_KEY"
        "secret_key" = "YOUR_SECRET_KEY"
    }
}
```

This setup only needs to be done once. Once configured, your experiments are logged and shown in the project section under the name of your project.

### 6.5 Run MLflow

To visualize experiment metrics and artifacts, run the following command from the **experiments_outputs** directory:

```bash
mlflow ui
```

## Appendix A: YAML syntax

**Example and terminology:**

An example of YAML code is shown below.

```yaml
preprocessing:
  rescaling:
    scale: 1/127.5
    offset: -1
  resizing:
    aspect_ratio: fit
    interpolation: nearest
```

The code consists of a number of nested "key-value" pairs. The colon character is used as a separator between the key
and the value.

Indentation is how YAML denotes nesting. The specification forbids tabs because tools treat them differently. A common
practice is to use 2 or 3 spaces but you can use any number of them.

We use "attribute-value" instead of "key-value" as in the YAML terminology, the term "attribute" being more relevant to
our application. We may use the term "attribute" or "section" for nested attribute-value pairs constructs. In the
example above, we may indifferently refer to "preprocessing" as an attribute (whose value is a list of nested
constructs) or as a section.

**Comments:**

Comments begin with a pound sign. They can appear after an attribute value or take up an entire line.

```yaml
preprocessing:
  rescaling:
    scale: 1/127.5   # This is a comment.
    offset: -1
  resizing:
    # This is a comment.
    aspect_ratio: fit
    interpolation: nearest
  color_mode: rgb
```

**Attributes with no value:**

The YAML language supports attributes with no value. The code below shows the alternative syntaxes you can use for such
attributes.

```yaml
attribute_1:
attribute_2: ~
attribute_3: null
attribute_4: None     # Model Zoo extension
```

The value *None* is a Model Zoo extension that was made because it is intuitive to Python users.

**Strings:**

You can enclose strings in single or double quotes. However, unless the string contains special YAML characters, you
don't need to use quotes. If a string value includes YAML special characters (for example ','), enclose it in single or
double quotes.

```yaml
resizing:
  aspect_ratio: "fit"
  interpolation: "nearest"
name: "Pepper,_bell___Bacterial_spot"
```

**Booleans:**

The syntaxes you can use for boolean values are shown below. Supported values have been extended to *True* and *False*
in the Model Zoo as they are intuitive to Python users.

```yaml
# YAML native syntax
attribute_1: true
attribute_2: false

# Model Zoo extensions
attribute_3: True
attribute_4: False
```

**Numbers and numerical expressions:**

Attribute values can be integer numbers, floating-point numbers or numerical expressions as shown in the YAML code
below.

```yaml
ReduceLROnPlateau:
  patience: 10    # Integer value
  factor: 0.1     # Floating-point value
  min_lr: 1e-6    # Floating-point value, exponential notation

rescaling:
  scale: 1/127.5  # Numerical expression, evaluated to 0.00784314
  offset: -1
```

**Lists:**

You can specify lists on a single line or on multiple lines as shown below.

```yaml
class_names: [ person, bicycle, car ]
```

is equivalent to:

```yaml
class_names:
  - person
  - bicycle
  - car
```

**Multiple attribute-value pairs on one line:**

```yaml
rescaling: { scale: 1/127.5, offset: -1 }
```

is equivalent to:

```yaml
rescaling:
  scale: 1/127.5
  offset: -1
```


