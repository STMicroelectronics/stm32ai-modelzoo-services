# Image Classification STM32 model training (TensorFlow)

This README shows how to train from scratch or apply transfer learning on an image classification model using a custom dataset. As an example, we will demonstrate the workflow on the [tf_flowers](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz) classification dataset.



## 1. Prepare the dataset

After downloading and extracting the dataset files, the dataset directory tree should look as below, if the split is predefined:
```bash
dataset_root_directory/
    train/      # if provided or created
        class_1/
            a_image_1.jpg
            a_image_2.jpg
        class_2/
            b_image_1.jpg
            b_image_2.jpg
    validation/ # if provided or created
    test/       # if provided or created

```
The dataset directory tree should look as below, if the split is not defined. 
```bash
dataset_root_directory/
   class_a/
      a_image_1.jpg
      a_image_2.jpg
   class_b/
      b_image_1.jpg
      b_image_2.jpg
```
The names of the subdirectories under the dataset root directory are the names of the classes.
Other dataset formats are not supported. The exceptions are the CIFAR-10/CIFAR-100 datasets. For these datasets, the official format in batches is supported.
Check [datasets](datasets.md) to have more details on the supported datasets.


## 2. Create your training configuration file
### 2.1 Overview

All the proposed services like the training of the model are driven by a configuration file written in the YAML language.

For training, the configuration file should include at least the following sections:

- `general`, describes your project, including project name, directory where to save models, etc.
- `operation_mode`, describes the service or chained services to be used.
- `model`, model detailed specification.
- `dataset`, describes the dataset you are using, including directory paths, class names, etc.
- `preprocessing`, specifies the methods you want to use for rescaling and resizing the images.
- `training`, specifies your training setup, including batch size, number of epochs, optimizer, callbacks, etc.
- `mlflow`, specifies the folder to save MLFlow logs.
- `hydra`, specifies the folder to save Hydra logs.

This tutorial only describes the settings needed to train a model. In the first part, we describe basic settings. At the end of this README, you can also find more advanced settings and callbacks supported.

Supported values for `operation_mode` are listed below. In chain names: `t` = training, `q` = quantization, `e` = evaluation, `b` = benchmarking, and `d` = deployment.

| `operation_mode` | Description |
|---|---|
| `training` | Train a model from the model zoo or your own model |
| `evaluation` | Evaluate a float or quantized model on a test/validation dataset |
| `quantization` | Quantize a float model |
| `prediction` | Run predictions with a float or quantized model |
| `benchmarking` | Benchmark a float or quantized model on STM32 targets |
| `deployment` | Deploy a model on STM32 targets |
| `chain_tqeb` | Sequentially: training, quantization, evaluation, benchmarking |
| `chain_tqe` | Sequentially: training, quantization, evaluation |
| `chain_eqe` | Sequentially: evaluation of float model, quantization, evaluation of quantized model |
| `chain_qb` | Sequentially: quantization, benchmarking |
| `chain_eqeb` | Sequentially: evaluation of float model, quantization, evaluation of quantized model, benchmarking |
| `chain_qd` | Sequentially: quantization, deployment |

Model file compatibility for `model.model_path` depends on the selected `operation_mode`:

| Operation mode | Accepted `model_path` formats |
|---|---|
| `evaluation` | Keras, ONNX (float or QDQ), or TFLite |
| `quantization`, `chain_eqe`, `chain_eqeb`, `chain_qb`, `chain_qd` | Keras or ONNX (float or QDQ) |
| `prediction` | Keras, ONNX (float or QDQ), or TFLite |
| `benchmarking` | Keras, TFLite, or ONNX (float or QDQ) |
| `deployment` | TFLite or ONNX (QDQ) |


### 2.2 General settings

The first section of the configuration file is the `general` section that provides information about your project.

```yaml
general:
   project_name: my_project
   logs_dir: logs
   saved_models_dir: saved_models
   global_seed: 123
   deterministic_ops: True
   gpu_memory_limit: 16
   num_threads_tflite: 4
```
If you want your experiments to be fully reproducible, you need to activate the `deterministic_ops` attribute and set it to True. Enabling the `deterministic_ops` attribute will restrict TensorFlow to use only deterministic operations on the device, but it may lead to a drop in training performance. It should be noted that not all operations in the used version of TensorFlow can be computed deterministically. If your case involves any such operation, a warning message will be displayed and the attribute will be ignored.

The `logs_dir` attribute is the name of the directory where the MLFlow and TensorBoard files are saved. The `saved_models_dir` attribute is the name of the directory where trained models are saved. These two directories are located under the top-level "hydra" directory (please see [chapter 2.8](#2-8) for Hydra information).

The `global_seed` attribute seeds Python, NumPy, and TensorFlow random generators at startup (default: `123`).

The `gpu_memory_limit` attribute sets an upper bound (in GB) for TensorFlow GPU memory usage. If omitted, memory usage is unlimited.

The `num_threads_tflite` attribute sets the number of threads used by the TFLite interpreter. It only impacts TFLite execution paths.


### 2.3 Dataset specification

Information about the dataset you want to use is provided in the `dataset` section of the configuration file, as shown in the YAML code below.

```yaml
dataset:
   dataset_name: tf_flowers
   class_names: [daisy, dandelion, roses, sunflowers, tulips]
   training_path: ../datasets/flower_photos
   validation_path:
   validation_split: 0.15
   test_path:
```
The state machine below describes the rules to follow when handling dataset paths for the training.
<div align="center" style="width:50%; margin: auto;">

![plot](../img/state_machine_training.JPG)
</div>

In this example, no validation set path is provided, so the available data under the *training_path* directory is split in two to create a training set and a validation set. By default, 80% of the data is used for the training set and the remaining 20% is used for the validation set. If you want to use a different split ratio, you need to specify in `validation_split` the ratio to be used for the validation set (value between 0 and 1).
No test set path is provided in this example to evaluate the model accuracy after training and quantization. Therefore, the validation set is used as the test set.
Please also refer to [datasets](datasets.md) to have more details on the supported datasets.


### 2.4 Dataset preprocessing

The images from the dataset need to be preprocessed before they are presented to the network. This includes rescaling and resizing, as illustrated in the YAML code below.

```yaml
preprocessing:
   rescaling: {scale: 1/127.5, offset: -1}
   resizing: {interpolation: nearest, aspect_ratio: "fit"}
   color_mode: rgb
```

The pixels of the input images are in the interval [0, 255], that is UINT8. If you set `scale` to 1./255 and `offset` to 0, they will be rescaled to the interval [0.0, 1.0]. If you set `scale` to 1/127.5 and `offset` to -1, they will be rescaled to the interval [-1.0, 1.0].

The `resizing` attribute specifies the image resizing methods you want to use:
- The value of `interpolation` must be one of *{"bilinear", "nearest", "bicubic", "area", "lanczos3", "lanczos5", "gaussian", "mitchellcubic"}*.
- The value of `aspect_ratio` must be either *"fit"* or *"crop"*. If you set it to *"fit"*, the resized images will be distorted if their original aspect ratio is not the same as the resizing size. If you set it to *"crop"*, images will be cropped as necessary to preserve the aspect ratio.

The `color_mode` attribute must be one of "*grayscale*", "*rgb*" or "*rgba*".


### 2.5 Data augmentation

Data augmentation is an effective technique to reduce the overfitting of a model when the dataset is too small or the classification problem to solve is too easy for the model.

The data augmentation functions to apply to the input images are specified in the `data_augmentation` section of the configuration file, as illustrated in the YAML code below.

```yaml
data_augmentation:
  random_contrast:
    factor: 0.4
  random_brightness:
    factor: 0.2
  random_flip:
    mode: horizontal_and_vertical
  random_translation:
    width_factor: 0.2
    height_factor: 0.2
  random_rotation:
    factor: 0.15
  random_zoom:
    width_factor: 0.25
    height_factor: 0.25
```

The data augmentation functions with their parameter settings are applied to the input images in their order of appearance in the configuration file. Refer to the [data augmentation documentation](../common/data_augmentation.md) for more information about the available functions and their arguments.

A script called *test_data_augment.py* is available in the **data_augmentation** directory. This script reads your configuration file, picks some images from the dataset, applies the data augmentation functions you specified to the images, and displays before/after images side by side. We strongly encourage you to run this script to develop your data augmentation and make sure that it is neither too aggressive nor too weak.


### 2.6 Loading a model

Information about the model you want to train is provided in the `model` section of the configuration file.

The YAML code below shows how you can use a MobileNet V2 model from the Model Zoo.

```yaml
model:
   model_name: mobilenetv2_a035 # name of an already existing model in the ST storage
   pretrained: True
   input_shape: (224, 224, 3) # input tensor dimensions, channel last for tensorflow
```

The `pretrained` attribute is set to "True", which indicates that you want to load the weights pretrained on the imagenet dataset and do a *transfer learning* type of training.
If `pretrained` was set to "False", no pretrained weights would be loaded in the model and the training would start *from scratch*, i.e., from randomly initialized weights.
Check [models](models.md) for more details on supported models.


### 2.7 Training setup

The training setup is described in the `training` section of the configuration file, as illustrated in the example below.

```yaml
training:
   batch_size: 64
   epochs: 400
   dropout: 0.3
   optimizer: 
      Adam: {learning_rate: 0.001}
   callbacks:
      ReduceLROnPlateau:
         monitor: val_accuracy
         factor: 0.5
         patience: 10
      EarlyStopping:
         monitor: val_accuracy
         patience: 60
```

The `batch_size`, `epochs`, and `optimizer` attributes are mandatory. All the others are optional.

The `dropout` attribute only makes sense if your model includes a dropout layer.

All the TensorFlow optimizers can be used in the `optimizer` subsection. All the TensorFlow callbacks can be used in the `callbacks` subsection, except the ModelCheckpoint and TensorBoard callbacks that are built-in and can't be redefined.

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



### 2.8 Hydra and MLflow settings

The `mlflow` and `hydra` sections must always be present in the YAML configuration file. The `hydra` section can be used to specify the name of the directory where experiment directories are saved and/or the pattern used to name experiment directories. With the YAML code below, every time you run the Model Zoo, an experiment directory is created that contains all the directories and files created during the run. The names of experiment directories are all unique as they are based on the date and time of the run.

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

To launch your model training using a real dataset, run the following command from the UC folder:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```
The trained .keras model can be found in the corresponding **experiments_outputs/** folder.


## 4. Visualize training results
### 4.1 Saved results

All training and evaluation artifacts are saved under the current output simulation directory **"outputs/{run_time}"**.

For example, you can retrieve the plots of the accuracy/loss curves as below:

![plot](../img/ic_Training_curves.JPG)


### 4.2 Run TensorBoard

To visualize the training curves logged by TensorBoard, go to **"outputs/{run_time}"** and run the following command:

```bash
tensorboard --logdir logs
```

And open the URL `http://localhost:6006` in your browser.


### 4.3 Run MLFlow

MLFlow is an API for logging parameters, code versions, metrics, and artifacts while running machine learning code and for visualizing results. To view and examine the results of multiple trainings, you can simply access the MLFlow Webapp by running the following command:

```bash
mlflow ui
```

And open the given IP address in your browser.


## 5. Advanced settings
### 5.1 Training your own model

You may want to train your own model rather than a model from the Model Zoo.

This can be done using the `model_path` attribute of the `model` section to provide the path to the model file to use, as illustrated in the example below.

```yaml
model:
   model_path: <path-to-a-Keras-model-file>    # Path to the model file to use for training

operation_mode: training

dataset:
   dataset_name: tf_flowers # for example
   class_names: [daisy, dandelion, roses, sunflowers, tulips]
   training_path: <training-set-root-directory>    # Path to the root directory of the training set.
   validation_split: 0.2                           # Use 20% of the training set to create the validation set.
   test_path: <test-set-root-directory>            # Path to the root directory of the test set.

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

The model file must be a Keras model file with a '.keras' filename extension.

About the model loaded from the file:
- If some layers are frozen in the model, they will be reset to trainable before training. You can use the `frozen_layers` attribute if you want to freeze these layers (or different ones).
- If you set the `dropout` attribute but the model does not include a dropout layer, an error will be thrown. Reciprocally, an error will also occur if the model includes a dropout layer but the `dropout` attribute is not set.
- If the model was trained before, the state of the optimizer won't be preserved as the model is compiled before training.


### 5.2 Resuming a training

You may want to resume a training that you interrupted or that crashed.

When running a training, the model is saved at the end of each epoch in the **'saved_models'** directory that is under the experiment directory. The model file is named 'last_augmented_model.keras'.

To resume a training, you first need to choose the experiment you want to restart from. Then, set the `resume_training` attribute of the `training` section has to be set to True and the `model_path` attribute of the `model` section must contain the path to the 'last_augmented_model.keras' file of the experiment. An example is shown below.

```yaml
operation_mode: training

model:
   model_path: <path to the 'last_augmented_model.keras' file of the interrupted/crashed training>

dataset:
   dataset_name: tf_flowers # for example
   class_names: [daisy, dandelion, roses, sunflowers, tulips]
   training_path: <training-set-root-directory>
   validation_split: 0.2
   test_path: <test-set-root-directory>

training:
   batch_size: 64
   epochs: 150      # The number of epochs can be changed for resuming.
   dropout: 0.3 
   frozen_layers: (0:1)
   optimizer:
      Adam:
         learning_rate: 0.001
   callbacks:         
      ReduceLROnPlateau:
         monitor: val_accuracy
         factor: 0.1
         patience: 10
   resume_training: True
```

The configuration file of the training you are resuming should be reused as is, the only exception being the number of epochs. If you make changes to the dropout rate, the frozen layers or the optimizer, they will be ignored and the original settings will be kept. Changes made to the batch size or the callback section will be taken into account. However, they may lead to unexpected results.

The state of the optimizer is saved in the **last_augmented_model.keras** file, so you will restart from where you left off. The model is called 'augmented' because it includes the rescaling and data augmentation preprocessing layers.

There are two other model files in the **saved_models** directory. The one that is called **best_augmented_model.keras** is the best augmented model that was obtained since the beginning of the training. The other one that is called **best_model.keras** is the same model as **best_augmented_model.keras**, but it does not include the preprocessing layers and cannot be used to resume a training. An error will be thrown if you attempt to do so.


### 5.3 Transfer learning

Transfer learning is a popular training methodology that is used to take advantage of models trained on large datasets, such as imagenet. The Model Zoo features that are available to implement transfer training are presented in the next sections.

#### 5.3.1 Using imagenet pretrained weights

Weights pretrained on the imagenet dataset are available for the MobileNetv1, MobileNetv2 models, Resnet50v2 and EfficientNetv2.

If you want to use imagenet pretrained weights, you need to add the `pretrained` attribute to the `model` section of the configuration file and set it to 'True', as shown in the YAML code below.

```yaml
model:
   model_name: mobilenetv2_a035
   input_shape: (224, 224, 3)
   pretrained: True
```

By default, no pretrained weights are loaded. If you want to make it explicit that you are not using the imagenet weights, you may add the `pretrained` attribute and set it to `False`.



#### 5.3.2 Freezing layers

Once the pretrained weights have been loaded in the model to train, some layers are often frozen, that is made non-trainable, before training the model. A commonly used approach is to freeze all the layers but the last one, which is the classifier.

By default, all the layers are trainable. If you want to freeze some layers, then you need to add the optional `frozen_layers` attribute to the `training` section of your configuration file. The indices of the layers to freeze are specified using the Python syntax for indexing into lists and arrays. Below are some examples.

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

Note that if you want to make it explicit that all the layers are trainable, you may add the `frozen_layers` attribute and leave it unset or set to *None*.


#### 5.3.3 Multi-step training

In some cases, better results may be obtained using multiple training steps.

The first training step is generally done with only a few trainable layers, typically the classifier only. Then, more and more layers are made trainable in the subsequent training steps. Some other parameters may also be adjusted from one step to another, in particular the learning rate. Therefore, a different configuration file is needed at each step.

The `model_path` attribute of the `model` section is available to implement such a multi-step training. At a given step, `model_path` is used to load the model that was trained at the previous step.

Assume for example that you are doing a 3 steps training. Then, your 3 configurations would look as shown below.

**Training step #1 configuration file (initial training):**

```yaml

model:
   model_name: mobilenetv2_a035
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


### 5.4 Creating your own custom model

You can create your own custom model and get it handled as any built-in Model Zoo model. If you want to do that, you need to modify a number of Python source code files that are all located under the */<MODEL-ZOO-ROOT>/image_classification/src* directory root.

An example of a custom model is given in the **models/custom_model.py** located in the */<MODEL-ZOO-ROOT>/image_classification/tf/src/models/*. The model is constructed in the body of the *get_custom_model()* function that returns the model. Modify this function to implement your own model.

In the provided example, the *get_custom_model()* function takes in arguments:
- `num_classes`, the number of classes.
- `input_shape`, the input shape of the model.
- `dropout`, the dropout rate if a dropout layer must be included in the model.

As you modify the *get_custom_model()* function, you can add your own arguments. Assume for example that you want to have an argument 'alpha' that is a float. First, add it to the interface of the *get_custom_model()* function. Then in */<MODEL-ZOO-ROOT>/image_classification/tf/wrappers/models/custom_models/custom_models.py* file, update TF_CUSTOM_MODEL_FNS dictionnary definition with 'alpha' and its value like this: 

```python
TF_CUSTOM_MODEL_FNS = {
    # Key: model name, Value: (wrapper function, dict of static kwargs)
    'custom_model':         (get_custom_model, {'alpha': 0.25}),
    'st_efficientnetlcv1':  (get_st_efficientnetlcv1, {}),
    'st_fdmobilenetv1':     (get_st_fdmobilenetv1,    {}),
    'st_mnistv1':           (get_st_mnistv1,     {}),
}
```

Then, your custom model can be used as any other Model Zoo model using the configuration file as shown in the YAML code below:

```yaml
model:
   model_name: custom_model
   input_shape: (128, 128, 3)

training:
   dropout: 0.2
```

### 5.5 Train, quantize, benchmark, and evaluate your model

In case you want to train and quantize a model, you can either launch the training operation mode followed by the quantization operation on the trained model (please refer to the [quantization](quantization.md) documentation that describes in detail the quantization part) or you can use chained services like launching [chain_tqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/chain_tqe_config.yaml) example with the command below:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tqe_config.yaml
```

In this specific example, the following operations are sequentially performed: 
- load a EfficientNet V2 B0 model with imagenet pre-trained weights 
- perform a full fine-tuning on tf_flowers dataset 
- quantize to 8-bits with onnx quantizer and with `quantization_split` (30% in this example) of the train dataset for calibration 
- evaluate the quantized model

In case you also want to execute a benchmark on top of training and quantizing services, it is recommended to launch the chain service called [chain_tqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/chain_tqeb_config.yaml) that stands for train, quantize, evaluate, benchmark like the example with the command below:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tqeb_config.yaml
```
In this specific example, the following operations are sequentially performed: 
- load a ResNet50 V2 model with imagenet pre-trained weights 
- perform a full fine-tuning on tf_flowers dataset 
- quantize to 8-bits with tflite quantizer and with `quantization_split` (30% in this example) of the train dataset for calibration 
- evaluate the quantized model
- benchmark it on the STM32H747I-DISCO board using the ST Edge AI Model Bench

## 6. Run and visualize chained services

### 6.1 Run the image classification chained service

After updating [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/user_config.yaml), run:

```bash
python stm32ai_main.py
```

You can also pass YAML attributes directly from the command line, for example:

```bash
python stm32ai_main.py operation_mode='chain_tqeb'
```

### 6.2 Visualize chained service results

Each run creates an experiment directory under `image_classification/experiments_outputs` with a timestamp-based name (`%Y_%m_%d_%H_%M_%S`).

Typical structure for a chained run:

```text
experiments_outputs/
   mlruns/
   <date-and-time>/
      stm32ai_main.log
      training_metrics.csv
      training_curves.png
      float_model_confusion_matrix_validation_set.png
      quantized_model_confusion_matrix_validation_set.png
      saved_models/
         best_augmented_model.keras
         last_augmented_model.keras
         best_model.keras
      quantized_models/
         quantized_model.tflite
         {model_name}.onnx
      logs/
      .hydra/
```

Key points:

- `stm32ai_main.log` records execution details.
- `best_augmented_model.keras` and `last_augmented_model.keras` include rescaling and data augmentation layers and are intended for Model Zoo workflows (for example, resume training).
- The quantized model is exported in `quantized_models/`.

### 6.3 Run TensorBoard

From an experiment directory, run:

```bash
tensorboard --logdir logs
```

### 6.4 Run ClearML

ClearML can be used to log and track experiments. If needed, create a `clearml.conf` with your credentials and optional proxy/SSL settings, then run the training or chain again to push results.

### 6.5 Run MLflow

To visualize experiment metrics and artifacts:

```bash
mlflow ui
```

## Appendix A: YAML syntax

**Example and terminology:**

An example of YAML code is shown below.

```yaml
preprocessing:
   rescaling:
      scale : 1/127.5
      offset : -1
   resizing:
      aspect_ratio: fit
      interpolation: nearest
```

The code consists of a number of nested "key-value" pairs. The column character is used as a separator between the key and the value.

Indentation is how YAML denotes nesting. The specification forbids tabs because tools treat them differently. A common practice is to use 2 or 3 spaces but you can use any number of them. 

We use "attribute-value" instead of "key-value" as in the YAML terminology, the term "attribute" being more relevant to our application. We may use the term "attribute" or "section" for nested attribute-value pairs constructs. In the example above, we may indifferently refer to "preprocessing" as an attribute (whose value is a list of nested constructs) or as a section.

**Comments:**

Comments begin with a pound sign. They can appear after an attribute value or take up an entire line.

```yaml
preprocessing:
   rescaling:
      scale : 1/127.5   # This is a comment.
      offset : -1
   resizing:
      # This is a comment.
      aspect_ratio: fit
      interpolation: nearest
   color_mode: rgb
```

**Attributes with no value:**

The YAML language supports attributes with no value. The code below shows the alternative syntaxes you can use for such attributes.

```yaml
attribute_1:
attribute_2: ~
attribute_3: null
attribute_4: None     # Model Zoo extension
```
The value *None* is a Model Zoo extension that was made because it is intuitive to Python users.

Attributes with no value can be useful to list in the configuration file all the attributes that are available in a given section and explicitly show which ones were not used.

**Strings:**

You can enclose strings in single or double quotes. However, unless the string contains special YAML characters, you don't need to use quotes.

This syntax:

```yaml
resizing:
   aspect_ratio: fit
   interpolation: nearest
```

is equivalent to this one:

```yaml
resizing:
   aspect_ratio: "fit"
   interpolation: "nearest"
```

**Strings with special characters:**

If a string value includes YAML special characters, you need to enclose it in single or double quotes. In the example below, the string includes the ',' character, so quotes are required.

```yaml
name: "Pepper,_bell___Bacterial_spot"
```

**Strings spanning multiple lines:**

You can write long strings on multiple lines for better readability. This can be done using the '|' (pipe) continuation character as shown in the example below.

This syntax:

```yaml
LearningRateScheduler:
   schedule: |
      lambda epoch, lr:
          (0.0005*epoch + 0.00001) if epoch < 20 else
          (0.01 if epoch < 50 else
          (lr / (1 + 0.0005 * epoch)))
```

is equivalent to this one:

```yaml
LearningRateScheduler:
   schedule: "lambda epoch, lr: (0.0005*epoch + 0.00001) if epoch < 20 else (0.01 if epoch < 50 else (lr / (1 + 0.0005 * epoch)))"
```

Note that when using the first syntax, strings that contain YAML special characters don't need to be enclosed in quotes. In the example above, the string includes the ',' character.

**Booleans:**

The syntaxes you can use for boolean values are shown below. Supported values have been extended to *True* and *False* in the Model Zoo as they are intuitive to Python users.

```yaml
# YAML native syntax
attribute_1: true
attribute_2: false

# Model Zoo extensions
attribute_3: True
attribute_4: False
```

**Numbers and numerical expressions:**

Attribute values can be integer numbers, floating-point numbers or numerical expressions as shown in the YAML code below.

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

This syntax:

```yaml
class_names: [daisy, dandelion, roses, sunflowers, tulips]
```
is equivalent to this one:

```yaml
class_names:
- daisy
- dandelion
- roses
- sunflowers
- tulips
```

**Multiple attribute-value pairs on one line:**

Multiple attribute-value pairs can be specified on one line as shown below.

This syntax:

```yaml
rescaling: { scale: 1/127.5, offset: -1 }
```
is equivalent to this one:

```yaml
rescaling:
   scale: 1/127.5
   offset: -1
```
