# Audio Event Detection STM32 model training

This guide shows how to train from scratch or apply transfer learning on an audio event detection (AED) model. As an example, we demonstrate the workflow on the [ESC-10](https://github.com/karolpiczak/ESC-50) classification dataset.

If you are training a model in order to deploy it with the STM32 application code, check the application specifications in the [deployment guide](deployment.md).

## 1. Prepare the dataset

ESC-10 is distributed as part of a larger dataset, ESC-50. Download the latest dataset release from [https://github.com/karolpiczak/ESC-50#download](https://github.com/karolpiczak/ESC-50#download), then extract the archive to a folder of your choice.

By default, the audio event detection use case expects datasets in ESC format: a folder containing the audio files, and a `.csv` file with at least a `filename` column and a `category` column. The model zoo also supports FSD50K, which is converted automatically to this format.

For details on the expected dataset format, ESC-10 and FSD50K setup, and the full list of dataset parameters, see the [datasets guide](datasets.md).

## 2. Create your training configuration file

### 2.1 Overview

All the services of the model zoo, such as training, evaluation, quantization and benchmarking, are driven by a configuration file written in the YAML language. This configuration file is called [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/user_config.yaml) and is located in the [audio_event_detection](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/audio_event_detection) use case directory. A minimal training example is also available in [training_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/config_file_examples/training_config.yaml).

This guide only describes the settings needed to train a model. More advanced settings are described at the end of this guide.

For the model file formats accepted by each operation mode, see the [models guide](models.md#25-using-a-model-file). For this guide, set `operation_mode` to `training`:

```yaml
operation_mode: training
```

#### Using an available configuration file

The [pretrained models in the ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models) directory contains several subfolders, one for each model architecture. Some of these models need quite different preprocessing, feature extraction and training parameters, and using different ones could lead to wildly varying performance.

**Each of these subdirectories contains the config.yaml file that was used to train the model.** To use these in training, copy them over to the [audio_event_detection](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/audio_event_detection) folder, rename them to `user_config.yaml`, and set `operation_mode` to `training`.

**If you want to reproduce the listed performance, we recommend you use these available YAML files. Performance may be quite different if you use different parameters.**

### 2.2 General settings

The first section of the configuration file is the `general` section that provides information about your project.

```yaml
general:
   project_name: myproject           # Project name. Optional, defaults to "<unnamed>".
   logs_dir: logs                    # Name of the directory where log files are saved. Optional, defaults to "logs".
   saved_models_dir: saved_models    # Name of the directory where model files are saved. Optional, defaults to "saved_models".
   global_seed: 120                  # Seed used to seed random generators (an integer). Optional, defaults to 120.
   deterministic_ops: False          # Enable/disable deterministic operations (a boolean). Optional, defaults to False.
   display_figures: True             # Enable/disable the display of figures (training learning curves and confusion matrices).
                                     # Optional, defaults to True.
   gpu_memory_limit: 5               # Maximum amount of GPU memory in GBytes that TensorFlow may use (an integer).
   num_threads_tflite: 4             # Number of threads for tflite interpreter. Optional, defaults to 1
```

The `logs_dir` attribute is the name of the directory where the MLflow and TensorBoard files are saved. The `saved_models_dir` attribute is the name of the directory where models are saved, which includes the trained models. These two directories are located under the top-level Hydra output directory.

The `global_seed` attribute specifies the value of the seed to use to seed the Python, NumPy and TensorFlow random generators at the beginning of the main script. This is an optional attribute, the default value being 120. If you do not want random generators to be seeded, set `global_seed` to `None` (not recommended as this makes training results less reproducible).

Even when random generators are seeded, it is often difficult to exactly reproduce results when the same operation is run multiple times. This typically happens when the same training script is run on different hardware. The `deterministic_ops` attribute can be used to enable the deterministic mode of TensorFlow. If enabled, an operation that uses the same inputs on the same hardware has the exact same outputs every time it is run. However, determinism should be used carefully as it comes at the expense of longer run times, and may lead to a drop in training performance. Not all operations in the used version of TensorFlow can be computed deterministically. If your case involves any such operation, a warning message is displayed and the attribute is ignored. Refer to the TensorFlow documentation for more details.

The `gpu_memory_limit` attribute sets an upper limit in GBytes on the amount of GPU memory TensorFlow may use. This is an optional attribute with no default value. If it is not present, memory usage is unlimited. If you have several GPUs, be aware that the limit is only set on logical gpu[0].

The `num_threads_tflite` parameter is only used as an input parameter for the TFLite interpreter. Therefore, it has no effect on `.h5`, `.keras` or `.onnx` models. This parameter may accelerate the TFLite model evaluation in the following operation modes: `evaluation` (if a `.tflite` file is specified in `model_path`), `chain_tqeb`, `chain_eqe`, `chain_tqe` and `chain_eqeb` (if the quantizer is `TFlite_converter`). However, the acceleration depends on your system resources.

### 2.3 Dataset specification

Information about the dataset you want to use is provided in the `dataset` section of the configuration file, as shown in the YAML code below.

```yaml
dataset:
  dataset_name: esc10 # Name of the dataset. Use 'esc10' for ESC-10, 'fsd50k' for FSD50K and 'custom' for any other dataset
  class_names: ['dog', 'chainsaw', 'crackling_fire', 'helicopter', 'rain', 'crying_baby', 'clock_tick', 'sneezing', 'rooster', 'sea_waves'] # Names of the classes to use when training your model
  file_extension: '.wav' # File extension of the audio files
  training_audio_path: ./datasets/ESC-50/audio # Mandatory
  training_csv_path:   ./datasets/ESC-50/meta/esc50.csv # Mandatory

  validation_audio_path: # Optional
  validation_csv_path: # Optional
  validation_split: 0.2  # Optional, default value is 0.2

  quantization_audio_path: # Optional
  quantization_csv_path: # Optional
  quantization_split: 0.1 # Optional

  test_audio_path: # Optional
  test_csv_path: # Optional

  use_garbage_class: False # See the "Out-of-distribution sample detection" section of the deployment guide
  n_samples_per_garbage_class: 2 # See the "Out-of-distribution sample detection" section of the deployment guide
  expand_last_dim: True # Set to True to make patches of shape (n_mels, n_frames, 1) instead of (n_mels, n_frames)
  seed: 120 # Optional, there is a default seed
  to_cache: True # Cache the resulting Tensorflow datasets
  shuffle: True # Shuffle the resulting Tensorflow datasets. Won't shuffle validation & test sets.
```

ESC-10 is made of a `.csv` file containing filenames and labels, and a folder containing all the audio files. You must provide a path to the `.csv` file and to the audio directory in the configuration file, as in the example above.

In this example, no validation set path is provided, so the available data under the `training_audio_path` directory is split in two to create a training set and a validation set. By default, 80% of the data is used for the training set and the remaining 20% is used for the validation set.

No test set path is provided in this example to evaluate the model accuracy after training. Therefore, the validation set is used as the test set.

For a description of every parameter in this section, see the [datasets guide](datasets.md).

### 2.4 Loading a model

Information about the model you want to train is provided in the `model` section of the configuration file.

The YAML code below shows how you can use a Yamnet-256 model from the ST Edge AI Model Explorer.

```yaml
model:
  model_name: yamnet_e256 # Name of the model
  input_shape: (64, 96, 1)
  pretrained: True # Set to True if you want to use pretrained weights provided in the ST Edge AI Model Explorer
                   # Yamnet-256 can only be used with pretrained weights.
```

The `pretrained` attribute is set to True, which indicates that you want to load a pretrained backbone and perform transfer learning. Yamnet-256 can only be used with pretrained weights, but this is not the case for other models.

The `input_shape` attribute MUST match the number of mels and the patch length set in the `feature_extraction` section.

For more information on the different modes of transfer learning (transfer learning, fine-tuning, training from scratch), see [Transfer learning](#53-transfer-learning). For more information on the models available in the ST Edge AI Model Explorer, see the [models guide](models.md).

You may want to use your own model instead of a model from the ST Edge AI Model Explorer. This is described in [Training your own model](#51-training-your-own-model).

### 2.5 Audio temporal domain preprocessing

When performing AED, it is customary to perform some preprocessing directly on the input waveform in the temporal domain before doing any feature extraction in the frequency domain, such as converting the waveform into a spectrogram.

In our case, we keep it simple, by resampling the input waveform to a target sample rate, clipping it between a minimum and maximum duration, removing silence, and repeating the waveform if it is shorter than the specified minimum duration.

The `preprocessing` section and its attributes are shown below.

```yaml
preprocessing:
  min_length: 1
  max_length : 10
  target_rate: 16000 # Must be either 16000 or 48000 if deploying on a STM32 board
  top_db: 60
  frame_length: 3200
  hop_length: 3200
  trim_last_second: False
  lengthen : 'after'
```

- `min_length`: *int*, desired minimum length of the waveform, in seconds.
- `max_length`: *int*, desired maximum length of the waveform, in seconds.
- `target_rate`: *int*, desired sampling rate. The resulting waveform is resampled to this rate before any further processing.
- `top_db`: *int*, decibel full-scale threshold for silence removal. Higher means more tolerance to silence. For example, using `top_db=30` removes more audio than using `top_db=60`, because in the second case, the average power of the signal in a frame must be below -60 dBFS for it to be removed, instead of -30 dBFS.
- `frame_length`: *int*, length of the frames used for silence removal, in number of samples.
- `hop_length`: *int*, hop length used for silence removal, in number of samples.
- `trim_last_second`: *boolean*, if True, cuts the waveform to an integer number of seconds. For example, if the resulting waveform would be 4 s and 500 ms long, this flag cuts it to 4 s instead.
- `lengthen`: *string*, valid values are `before` or `after`. If set to `before`, audio repetition is performed before silence removal. If set to `after`, audio repetition is performed after silence removal.
  **WARNING**: setting this option to `before` may result in the resulting waveform being shorter than `min_length`, which can cause all manner of bugs (for example, not being able to extract at least one patch from a clip). Set to `after` if you are unsure.

Different models are trained using different sets of preprocessing parameters, and using different ones may lead to poor performance. See [Using an available configuration file](#using-an-available-configuration-file) for instructions on how to retrieve the configuration files used to train the pretrained models provided in the ST Edge AI Model Explorer.

### 2.6 Audio feature extraction (frequency domain preprocessing)

In a typical AED pipeline, once the temporal domain preprocessing has been performed on the input waveform, it is usually converted to a frequency-domain representation, such as a mel-spectrogram or an array of MFCC coefficients, and the model is trained on this representation.

In the model zoo, the input waveform is converted to a log-mel spectrogram. This spectrogram is then cut into several patches of fixed size, and each patch is fed as input to the model. When running the model on the board, patches are computed on the fly, and passed as input to the model in real time.

Different models expect spectrograms computed with different parameters. You can refer to the `config.yaml` files provided with the pretrained models in the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models) to find out which parameters were used for each model.

The `feature_extraction` section and its attributes are shown below.

```yaml
feature_extraction:
  patch_length: 96
  n_mels: 64
  overlap: 0.25
  n_fft: 512 # Must be a power of 2 if deploying on a STM32 board
  hop_length: 160
  window_length: 400
  window: hann
  center: False
  pad_mode: constant
  power: 1.0
  fmin: 125
  fmax: 7500
  norm: None
  htk : True
  to_db : False
```

- `patch_length`: *int*, number of frames to include in each patch. Patches are of shape (`n_mels`, `patch_length`).
- `n_mels`: *int*, number of mel filter bins. Patches are of shape (`n_mels`, `patch_length`).
- `overlap`: *float*, real number between 0 and 1. Proportion of overlap between patches. The total overlap with all other patches is double this value. For example, if `overlap` is set to 0.25, with `patch_length=40`, then patch N shares its first 10 frames with patch N-1, and its last 10 frames with patch N+1, for a total of 20 frames shared with other patches, that is half its frames.
- `n_fft`: *int*, size of the FFT, in number of samples. Must be a power of 2 if deploying on an STM32 board.
- `hop_length`: *int*, hop length (that is, the number of successive samples) between different frames, in number of samples.
- `window_length`: *int*, size of the signal window. Set equal to `n_fft` if you want to avoid window padding.
- `window`: *string*, window type. Only Hanning windows (`hann`) are currently supported for deployment on STM32 boards.
- `center`: *boolean*, if True, frames are centered, that is, frame `n` is centered around sample number `n * hop_length`. If False, frames begin at sample number `n * hop_length`.
- `pad_mode`: *string*, padding mode used if `center` is True. If `center` is False, it has no effect.
- `power`: *float*, exponent for the magnitude spectrogram. Set to 1.0 for an energy spectrogram, and 2.0 for a power spectrogram. Other values are invalid.
- `fmin`: *int*, minimum frequency used when computing mel filter bins.
- `fmax`: *int*, maximum frequency used when computing mel filter bins.
- `norm`: *string*, mel filter weights normalization. Set to `slaney` or `None` if you are unsure. **Some models, like Yamnet, expect no normalization (that is, this parameter set to `None`).**
- `htk`: *boolean*, if True, use the [HTK](https://htk.eng.cam.ac.uk/) formula to compute mel filter weights. Set to False if you are unsure. **Some models, like Yamnet, expect this to be True.**
- `to_db`: *boolean*, if set to True, log-mel spectrograms are expressed in dBFS units. Set to True if you are unsure. **Some models, like Yamnet, expect this to be False.**

Different models are trained using different sets of feature extraction parameters, and using different ones may lead to poor performance. See [Using an available configuration file](#using-an-available-configuration-file) for instructions on how to retrieve the configuration files used to train the pretrained models provided in the ST Edge AI Model Explorer.

### 2.7 Data augmentation

Data augmentation has proved an effective technique to reduce the overfitting of a network and make it generalize better. It is generally useful when the dataset is small.

If you want your model's performance to transfer well to real-world, real-time inference, it is important to apply data augmentation during training, in order to make your model robust to various perturbations. This may degrade the performance displayed when evaluating the model on its validation or test set, however the model's performance when running on the board is very often improved.

The data augmentation provided in the model zoo is applied directly on the input patches (as opposed to on the waveform), because it would be too expensive to recompute the patches each epoch.

The data augmentation currently available in the model zoo is rudimentary, but more will be coming in future updates.

The data augmentation layers applied to input patches during training are specified in the optional `data_augmentation` section of the configuration file. They are only applied during training.

An example of a data augmentation section is shown below.

```yaml
data_augmentation:
  GaussianNoise:
    enable: True
    scale : 0.1
  VolumeAugment:
    enable: True
    min_scale: 0.8
    max_scale: 1.2
  SpecAug:
    enable : False
    freq_mask_param: 1
    time_mask_param: 1
    n_freq_mask: 3
    n_time_mask: 4
    mask_value : 0
```

- `GaussianNoise`: adds Gaussian noise to spectrogram patches. The amplitude of values in your spectrograms can change greatly depending on normalization and whether the decibel scale is used. This is especially dependent on whether you are using spectrograms in dBFS scale or not, and the type of normalization used. Make sure to set this parameter accordingly.
  - `enable`: set to True to enable this data augmentation layer.
  - `scale`: standard deviation (that is, scale) of the Gaussian noise to add to the spectrogram patches.
- `VolumeAugment`: randomly scales the volume of spectrogram patches. The volume of spectrogram patches is randomly scaled by a float picked for each batch uniformly between `min_scale` and `max_scale`. This layer automatically differentiates between decibel and non-decibel scales, so unlike with `GaussianNoise`, you do not need to adapt the scales yourself.
  - `enable`: set to True to enable this data augmentation layer.
  - `min_scale`: *float*, minimum scale for random volume scaling.
  - `max_scale`: *float*, maximum scale for random volume scaling.
- `SpecAug`: [SpecAugment](https://arxiv.org/abs/1904.08779). SpecAugment randomly masks contiguous columns or rows in a spectrogram. Implementation by MichaelisTrofficus, taken from [https://github.com/MichaelisTrofficus/spec_augment](https://github.com/MichaelisTrofficus/spec_augment).
  **WARNING**: this can really degrade your model performance if used improperly, and can sometimes lead to drastic drops in performance. When in doubt, leave it disabled.
  - `enable`: set to True to enable this data augmentation layer.
  - `freq_mask_param`: *int*, number of rows to mask in each contiguous block.
  - `time_mask_param`: *int*, number of columns to mask in each contiguous block.
  - `n_freq_mask`: *int*, number of contiguous blocks to mask on the frequency axis.
  - `n_time_mask`: *int*, number of contiguous blocks to mask on the time axis.
  - `mask_value`: *float*, value to replace masked values with. Be sure to set this properly relative to the scale of values in your spectrogram, otherwise performance will be very poor.

### 2.8 Training setup

A `training` section is required in all the operation modes that include a training, namely `training`, `chain_tqeb` and `chain_tqe`. The training setup is described in this section, as illustrated in the example below.

```yaml
training:
  fine_tune: False # Set to True if you want to fine-tune a pretrained model from the ST Edge AI Model Explorer
  dropout: 0 # Set to a float >0 to add dropout to the last layer of the model
  batch_size: 16
  epochs: 50 # Number of epochs to run
  resume_training: # Optional, use to resume a training from a previous experiment.
  optimizer:
    Adam:  # Use the ADAM optimizer with learning rate 0.001
      learning_rate: 0.001
  callbacks:          # Use the ReduceLROnPlateau and EarlyStopping Keras callbacks
    ReduceLROnPlateau:
      monitor: val_accuracy
      mode: max
      factor: 0.5
      patience: 100
      min_lr: 1.0e-05
    EarlyStopping:
      monitor: val_accuracy
      mode: max
      restore_best_weights: true
      patience: 60
```

The `batch_size` and `epochs` attributes are mandatory.

The `dropout` attribute is optional. By default, no dropout layer is inserted in the model.

All the Keras optimizers are supported. If you are not passing any argument to the optimizer, you may write it on one line. For example: `optimizer: Adam`.

The `callbacks` subsection is optional. All the Keras callbacks are supported. Several callbacks are built-in and cannot be redefined, including ModelCheckpoint, TensorBoard and CSVLogger.

A variety of learning rate schedulers are provided with the model zoo. If you want to use one of them, include it in the `callbacks` subsection. For a description of the available schedulers and the learning rate plotting utility, see the [learning rate schedulers guide](../common/lr_schedulers.md).

- `fine_tune`: *boolean*, if True, and `model.pretrained` is also True, perform fine-tuning by unfreezing the backbone weights. Leave as False if you only want to perform transfer learning.
- `dropout`: *float*, adds dropout to the last layer of your model if set to a float > 0. Disabled if set to 0.
- `batch_size`: *int*, batch size of the various datasets (training, validation, test, quantization) used in the model zoo.
- `epochs`: *int*, number of epochs to train the model for. You will want to set this to a larger number when training from scratch.
- `resume_training`: *boolean*, optional. See [Resuming a training](#52-resuming-a-training).
- `optimizer`: a Keras optimizer. Use `Adam` if unsure.
  - `learning_rate`: *float*, initial learning rate.
- `callbacks`: any Keras callback, including learning rate schedulers.

The best model obtained at the end of the training is saved in the `experiments_outputs/<date-and-time>/saved_models` directory and is called `best_model.keras` (see [Saved results](#41-saved-results)). Make sure not to use the `best_augmented_model.keras` file for deployment or evaluation as it includes the data augmentation layers.

### 2.9 Hydra and MLflow settings

The `mlflow` and `hydra` sections must always be present in the YAML configuration file. The `hydra` section can be used to specify the name of the directory where experiment directories are saved and/or the pattern used to name experiment directories. With the YAML code below, every time you run the model zoo, an experiment directory is created that contains all the directories and files created during the run. The names of experiment directories are all unique as they are based on the date and time of the run.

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

### 3.1 Run the training

If you chose to modify the [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/user_config.yaml), run the following command from the [audio_event_detection](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/audio_event_detection) directory:

```bash
python stm32ai_main.py
```

If you chose to update the [training_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/config_file_examples/training_config.yaml) and use it, run the following command from the same directory:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```

### 3.2 Model evaluation after training

After training is completed, your model is evaluated on the validation set. Additionally, if you have provided a test set (see [Dataset specification](#23-dataset-specification)), the model is also evaluated on the provided test set.

Two kinds of accuracies are reported: patch-level accuracy, and clip-level accuracy. As explained in [Audio feature extraction](#26-audio-feature-extraction-frequency-domain-preprocessing), each audio clip is converted to a spectrogram and split into patches before being passed to the model.

Once the model has made predictions on each patch, there is a predicted label vector per patch, so the accuracy can be computed patch per patch: this is patch-level accuracy. The predictions can also be aggregated based on which audio clip each patch belonged to, giving a single predicted label vector for each audio clip. These are used to compute clip-level accuracy.

Because clip-level accuracy aggregates several predictions, it is typically higher than patch-level accuracy.

## 4. Visualize training results

### 4.1 Saved results

All training artifacts, figures, and models are saved under the output directory specified in the `hydra` section of the configuration file. By default, the output directory is `experiments_outputs/<date_time_of_your_run>/`. This behavior can be changed. This directory does not exist before you run the model zoo at least once.

This directory contains the following files:

- The `.hydra` folder contains Hydra logs.
- The `logs` folder contains TensorBoard logs, as well as a `train_metrics.csv` file containing the training metrics for each epoch.
- The `saved_models` directory contains the output float models (if there are any):
  - `best_augmented_model.keras` is the float model that obtained the best validation accuracy, with the data augmentation layers still attached.
  - `last_augmented_model.keras` is the float model obtained in the last epoch, with the data augmentation layers still attached.
  - `best_model.keras` is the float model that obtained the best accuracy without any of the data augmentation layers. It is ready to quantize.
- The `quantized_models` directory contains the output quantized model (if there is one).
- `stm32ai_main.log` is a text log of the events that happened during this run of the model zoo.
- Several confusion matrices, as well as plots of the loss and validation accuracy curves during training, are included.

### 4.2 Run TensorBoard

To visualize the training curves logged by TensorBoard, go to the output directory (by default, `experiments_outputs/<date_time_of_your_run>/`) and run the following command:

```bash
tensorboard --logdir logs
```

Then open the URL `http://localhost:6006` in your browser.

### 4.3 Run MLflow

MLflow is an API for logging parameters, code versions, metrics, and artifacts while running machine learning code and for visualizing results. The model zoo lets you use MLflow to easily visualize the results and metrics obtained in multiple trainings.

To view and examine the results of multiple trainings, access the MLflow web app by running the following command from the `./experiments_outputs/` directory:

```bash
mlflow ui
```

Then open the given IP address in your browser.

MLflow logs for each model zoo run are stored by default under the `./experiments_outputs/mlruns/` folder. This folder does not exist before you run the model zoo at least once.

### 4.4 Run ClearML

ClearML is an open-source tool used for logging and tracking machine learning experiments. It allows you to record metrics, parameters, and results, making it easier to monitor and compare different runs.

Follow these steps to configure ClearML for logging your results. This setup only needs to be done once. If you have already configured ClearML, your results are automatically logged and available in your session.

- Sign up for free to the [ClearML Hosted Service](https://app.clear.ml), then go to your ClearML workspace and create new credentials.
- Create a `clearml.conf` file and paste the credentials into it. If you are behind a proxy or using SSL portals, add `verify_certificate = False` to the configuration to make it work. Here is an example of what your `clearml.conf` file might look like:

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

Once configured, your experiments are logged directly and shown in the project section under the name of your project.

## 5. Advanced settings

### 5.1 Training your own model

You may want to train your own model rather than a model from the ST Edge AI Model Explorer. This can be done using the `model_path` attribute to provide the path to the model file you want to use, as shown in the YAML code below. You still need `dataset`, `preprocessing` and `feature_extraction` sections, but they are omitted here for the sake of readability.

```yaml
model:
   model_path: <path-to-a-Keras-model-file>    # Path to the model file to use for training

operation_mode: training

training:
  dropout: 0
  batch_size: 16
  epochs: 2
  resume_training: # Optional, use to resume a training from a previous experiment.
  optimizer:
    Adam:
      learning_rate: 0.001
  callbacks:          # Optional section
    ReduceLROnPlateau:
      monitor: val_accuracy
      mode: max
      factor: 0.5
      patience: 100
      min_lr: 1.0e-05
    # LRWarmupCosineDecay:
    #   initial_lr: 0.0001
    #   warmup_steps: 100
    #   max_lr: 0.005
    #   hold_steps: 100
    #   decay_steps: 800
    #   end_lr: 5.0e-05
    EarlyStopping:
      monitor: val_accuracy
      mode: max
      restore_best_weights: true
      patience: 60
```

The model file must be a Keras model file with a `.h5` or `.keras` filename extension.

Note that:

- If some layers are frozen in the model file, they are reset to trainable before training.
- If you set the `dropout` attribute but the model does not include a dropout layer, an error is thrown. Reciprocally, an error also occurs if the model includes a dropout layer but the `dropout` attribute is not set.
- If the model file was saved with the optimizer, its state is not preserved as the model file is compiled before training.

### 5.2 Resuming a training

You may want to resume a training that you interrupted or that crashed.

When training a model, the model is saved at the end of each epoch in the current experiment output directory tree. The model file is in the `experiments_outputs/<date-and-time>/saved_models` directory and is named `last_augmented_model.keras` (see [Saved results](#41-saved-results)).

To resume a training, choose the experiment you want to restart from, set the `resume_training` attribute in the `training` section to True, and set `model_path` in the `model` section to the `last_augmented_model.keras` model file of this experiment. An example is shown in the YAML code below. You still need `dataset`, `preprocessing` and `feature_extraction` sections, but they are omitted here for the sake of readability.

```yaml
operation_mode: training

model:
  model_path: <path-to-a-Keras-model-file>   # Path to the 'last_augmented_model.keras' file to resume training from

training:
   batch_size: 16
   epochs: 50
   resume_training: True
```

It is recommended that you restart from the same configuration file that you used for the training you are resuming. If you make changes to the dropout rate, the frozen layers or the optimizer, they are ignored and the settings from the training you are resuming are kept. Changes made to the batch size, number of epochs and callbacks are taken into account.

There are two other model files in the same directory as the `last_augmented_model.keras` file. The one called `best_augmented_model.keras` is the best model that was obtained and can be used to resume a training. The other one, called `best_model.keras`, is the same model but it cannot be used to resume a training as it does not include the data augmentation layers.

### 5.3 Transfer learning

Transfer learning is a popular training technique used to take advantage of models trained on large datasets.

The ST Edge AI Model Explorer offers pretrained backbones for various models, and the ability to perform transfer learning or fine-tuning using these backbones.

To use a pretrained backbone, set the `model.pretrained` attribute of your configuration file to True (see [Loading a model](#24-loading-a-model)). This loads a pretrained backbone, freezes the backbone weights, and adds a trainable classification head on top of the backbone. The backbone is treated as a frozen feature extractor.

If you also want to make the backbone weights trainable, set the `training.fine_tune` attribute to True (see [Training setup](#28-training-setup)). This unfreezes all the backbone weights that were loaded, making all the weights in your model trainable.

The table below summarizes the available options:

| `pretrained` | `fine_tune` | Trainable weights | Method |
|:-------------|:------------|:------------------|:-------|
| True | False | Classification head only | Transfer learning |
| True | True | All | Fine-tuning |
| False | False or True | All | Training from scratch |

For a step-by-step example, see the [fine-tuning tutorial](../tutorials/how_to_finetune_a_model_zoo_model_on_my_own_dataset_aed.md).

### 5.4 Creating your own custom model

You can create your own custom model and get it handled as any built-in model zoo model. To do that, you need to modify a number of Python source code files that are all located under the `audio_event_detection/tf/src` directory.

An example of a custom model is given in the [models/custom_model.py](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/tf/src/models/custom_model.py) file. The model is constructed in the body of the `get_custom_model()` function that returns the model. Modify this function to implement your own model.

In the provided example, the `get_custom_model()` function takes the following arguments:

- `num_classes`, the number of classes.
- `input_shape`, the input shape of the model.
- `dropout`, the dropout rate if a dropout layer must be included in the model.

As you modify the `get_custom_model()` function, you can add your own arguments. Assume for example that you want to have an argument `alpha` that is a float. Then, add it to the interface of the function.

Then, your custom model can be used as any other model zoo model using the configuration file as shown in the YAML code below:

```yaml
model:
   model_name: custom
   alpha: 0.5       # The argument you added to get_custom_model().
   input_shape: (64, 50, 1)
```

For a step-by-step example, see the [custom model tutorial](../tutorials/how_to_define_and_train_my_own_model_aed.md).

## 6. Run chained services

If you want to run multiple steps in one launch, you can use chained services that include a training:

- `chain_tqe`: training, quantization of the trained model, evaluation of the quantized model.
- `chain_tqeb`: training, quantization of the trained model, evaluation of the quantized model, benchmarking of the quantized model.

The [chain_tqe_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/config_file_examples/chain_tqe_config.yaml) and [chain_tqeb_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/config_file_examples/chain_tqeb_config.yaml) files provide examples. In addition to the sections described in this guide, they need a `quantization` section (see the [quantization guide](quantization.md)) and, for `chain_tqeb`, `tools` and `benchmarking` sections (see the [benchmarking guide](benchmarking.md)).

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tqeb_config.yaml
```