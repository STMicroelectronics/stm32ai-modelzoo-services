# Speech Enhancement model training

This guide shows how to train a speech enhancement model with PyTorch using the STM32 model zoo. It uses the CSTR VCTK + DEMAND dataset, colloquially and henceforth referred to as the Valentini dataset.

The model zoo supports and provides models that operate in the frequency domain: models take magnitude spectrograms as input, and output a mask of the same shape. See the [models guide](models.md) for details on the expected model input and output, and on the available architectures.

## 1. Prepare the dataset

Download and extract the Valentini dataset, or prepare your own dataset, following the [datasets guide](datasets.md).

## 2. Create your configuration file

### 2.1 Overview

The training, evaluation, quantization, benchmarking, and deployment of the model are driven by a configuration file written in the YAML language. This configuration file is called [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/user_config.yaml) and is located in the [root folder of the speech enhancement use case](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/speech_enhancement). A ready-to-use training example is available in [training_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/training_config.yaml).

This guide only describes the settings needed to run the training service. The other sections are described in the [evaluation](evaluation.md), [quantization](quantization.md), [benchmarking](benchmarking.md), and [deployment](deployment.md) guides.

### 2.2 Using a premade configuration file

The [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models) contains premade configuration files, each with the appropriate preprocessing, feature extraction, and training parameters. Using different ones could lead to wildly varying performance.

**Each of these subfolders contains the configuration file that was used to train the model.** To use one in training, copy it to the [root folder of the speech enhancement use case](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/speech_enhancement) and rename it to `user_config.yaml`. Then, change the `operation_mode` attribute to `training`.

**If you want to reproduce the listed performance, we recommend you use these configuration files. Performance may be quite different if you use different parameters.**

### 2.3 Operation mode

The `operation_mode` attribute of the configuration file lets you choose which service of the model zoo you want to use (training, evaluation, quantization, deployment, or benchmarking). You can also chain these services together. The available operation modes are listed in the operation modes table of the Speech Enhancement landing page.

For this guide, set `operation_mode` to `training`:

```yaml
operation_mode: training
```

### 2.4 General settings

The first section of the configuration file is the `general` section that provides information about your project.

```yaml
general:
  project_name: speech_enhancement_project
  logs_dir: logs # Name of the directory where logs are saved
  saved_models_dir: saved_models # Name of the directory where models are saved
  gpu_memory_limit: 0.5 # Fraction of GPU's memory to use.
  display_figures: True # Set to True to display figures. Figures are saved even if set to False.
```

The `logs_dir` and `saved_models_dir` directories are located under the output directory specified in the `hydra` section (see [Visualize training results](#5-visualize-training-results)).

The `gpu_memory_limit` attribute tells PyTorch how much of the GPU's memory can be used. It must be a float in (0, 1). The GPU is used for training models, and for evaluating PyTorch models. It is not used when evaluating ONNX models, quantizing models, benchmarking, or deploying models.

You can also choose not to use a GPU at all by setting `device` to `cpu` in the appropriate sections.

### 2.5 Model settings

Information about the model you wish to train is provided in the `model` and `model_specific` sections of the configuration file, as shown in the YAML code below:

```yaml
model:
  model_name: stft_tcnn_medium_sigmoid
  input_shape: (1,257)
  model_path: # Optional. Path to a PyTorch checkpoint (.pt, .pth or .pth.tar) to start training from.

model_specific:
  # Parameters specific to your model type, e.g. n_blocks, tcn_latent_dim for STFT-TCNN
  n_blocks: 2
  num_layers: 3
  in_channels: 257
  tcn_latent_dim: 512
  init_dilation: 2
  mask_activation: "sigmoid"
```

- `model_name`: Architecture of the model you want to train. Must be one of `stft_tcnn_medium_sigmoid`, `convlstm`, or `custom`. See the [models guide](models.md) for a description of each architecture, and for instructions on defining your own model.
- `input_shape`: Input shape of the model, without the batch dimension, in the form (1, `n_fft` // 2 + 1). It is used to name the output model files.
- `model_path`: Optional path to a PyTorch checkpoint (state dict) with a `.pt`, `.pth`, or `.pth.tar` extension. If provided, the checkpoint is loaded into the model before training starts. This can be useful to start training from specific model weights. If not provided, training starts from random weights. The checkpoint must be compatible with the specified `model_name` and `model_specific` attributes.

The `model_specific` section lets you modify parameters of the architecture you chose. It contains different attributes for different models, described in the [models guide](models.md).

### 2.6 Dataset specification

Information about the dataset you want to use is provided in the `dataset` section of the configuration file:

```yaml
dataset:
  dataset_name: valentini # Or "custom"
  root_folder: /local/datasets/Valentini # Root folder of the Valentini dataset. Only used if dataset_name is "valentini"
  n_speakers: 56 # For Valentini, 28 or 56 speaker dataset. Does nothing if dataset_name is "custom"
  file_extension: '.wav' # Extension of audio files. Valentini dataset uses .wav
  num_validation_samples: 100 # N° of samples or fraction of training set to include in validation set.
  shuffle: True # If True, training dataset is shuffled each epoch
  random_seed: 42 # Required. Seed used to split the training/validation sets and to sample clips, including the quantization set.
```

For a description of every attribute of this section, including those used for custom datasets, see the [datasets guide](datasets.md).

### 2.7 Audio preprocessing

The general flow of inference is the following: a complex spectrogram of the noisy audio is computed by performing a Short-Time Fourier Transform, and the corresponding magnitude spectrogram is given as input to the model.

The model outputs a mask of the same shape as its input, and this mask is applied to the complex spectrogram. The masked complex spectrogram is then transformed back to the time domain by inverse STFT. This gives us the denoised time-domain signal.

You can additionally choose whether or not to peak normalize your audio data, and which preprocessing pipeline to use.

The `preprocessing` section handles this part of the pipeline. It is used by the training, evaluation, quantization, and deployment services. An example is shown below.

```yaml
preprocessing:
  pipeline_type: LibrosaSpecPipeline # Only LibrosaSpecPipeline is supported.
  peak_normalize: False
  sample_rate: 16000
  n_fft: 512
  hop_length: 160
  win_length: 400
  window: hann
  center: True
  power: 1
```

**Important:** Currently, only the `LibrosaSpecPipeline` pipeline type is supported. Other pipelines are present in [freq_pipeline.py](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/pt/src/preprocessing/freq_pipeline.py), but they are not supported by the rest of the code in the model zoo nor by the on-board application code. You can experiment with them, but be ready for bugs.

- `pipeline_type`: Type of preprocessing pipeline to use. Currently, should be left to `LibrosaSpecPipeline`.
- `peak_normalize`: *bool*, if True, audio clips are peak normalized before STFT.
- `sample_rate`: *int*, sampling rate to use. Audio clips are resampled if necessary to match this sampling rate. **For now, only 16 kHz is supported for deployment on STM32N6.**
- `n_fft`: *int*, size of the FFT, in number of samples.
- `hop_length`: *int*, hop length (that is, number of successive samples) between different frames, in number of samples.
- `win_length`: *int*, size of the signal window. Set it equal to `n_fft` if you want to avoid window padding.
- `window`: *string*, window type. Passed to `librosa.filters.get_window()`.
- `center`: *bool*, if True, frames are centered, that is, frame `n` is centered around sample number `n * hop_length`. If False, frames begin at sample number `n * hop_length`.
- `power`: *float*, exponent for the magnitude spectrogram. Set to 1 for an energy spectrogram, and 2 for a power spectrogram.

**Important:** If training a model with a loss that requires an ISTFT (for example, `wave_snr` or `wave_sisnr`), keep `center` set to `True`, as the `torch.istft` function used to provide a differentiable inverse STFT implementation does not accept `center` = `False`.

Different models are trained using different sets of preprocessing parameters, and using different ones may lead to poor performance. See [Using a premade configuration file](#22-using-a-premade-configuration-file) for instructions on how to retrieve the configuration files used to train the pretrained models provided in the ST Edge AI Model Explorer.

### 2.8 Training setup

The training setup is described in the `training` section of the configuration file, as illustrated in the example below. A `training` section is required in all the operation modes that include a training, namely `training`, `chain_tqeb`, and `chain_tqe`.

```yaml
training:
 device: cuda:0 # Device on which to run training
 epochs: 100 # Number of epochs

 # Optimizer parameters
 optimizer: Adam # Can use any torch optimizer
 # Add additional arguments to be passed to the optimizer to this dict
 optimizer_arguments: {lr: 0.001}

 # Training loop parameters
 loss: spec_mse # one of ["wave_mse", "wave_snr", "wave_sisnr", "spec_mse"]. wave_* losses require preprocessing.center: True
 batching_strategy: pad # one of ["trim", "pad"]

 # Dataloader parameters
 num_dataloader_workers: 4 # Should divide batch_size. Set to 0 if on Windows and having issues.
 batch_size: 16 # Recommend keeping it low if using "trim" batching strategy

 # Reference metric used for early stopping, and saving the best model produced during training
 reference_metric: pesq # One of 'train_loss' (waveform MSE on the validation set), 'pesq', 'stoi', 'snr', 'si-snr'

 # Early stopping parameters
 early_stopping: True # True/False to enable/disable
 early_stopping_patience: 50 # Number of epochs with no improvement in reference_metric before training stops.

 # Regularization parameters
 # Comment the following block to remove all regularization during training.
 regularization:
  weight_clipping_max: 1.0 # Leave empty to disable weight clipping
  activation_regularization: 1e-4 # Leave empty to disable activation regularization
  act_reg_layer_types: [Conv1d, DepthwiseSeparableConv] # Type of layers to regularize
  act_reg_threshold: 50.0 # Will not penalize activations below threshold. Leave empty to penalize all activations.
  penalty_type: l2 # "l1" or "l2"

 # Checkpointing and snapshotting parameters
 save_every: 2 # Saves a checkpoint and snapshot every n epochs
 snapshot_path:  # Set this to a previously saved training snapshot to resume training.
 ckpt_path: ckpts/ # Path to checkpoints, relative to the output directory
 logs_filename: training_logs.csv # Saved in the training_logs folder of the output directory

 # ONNX exporting parameters
 opset_version: 17
```

Some comments:

- Use the `device` attribute to choose where to run your training. `cpu` runs on CPU, `cuda:0` runs on the first CUDA-enabled GPU, `cuda:1` on the second, etc.
- `optimizer` accepts any optimizer found in the [torch.optim](https://pytorch.org/docs/stable/optim.html) module.
- `optimizer_arguments` is a dict passed directly to your chosen PyTorch optimizer. It must contain at least the `lr` key, and you can give many more arguments than just the learning rate (for example, momentum).
- `loss` can be one of four different losses:
  - `spec_mse`: MSE between the clean and denoised complex spectrograms.
  - `wave_mse`: MSE between the clean and denoised waveforms.
  - `wave_snr`: SNR between the clean and denoised waveforms, in dB.
  - `wave_sisnr`: scale-invariant SNR between the clean and denoised waveforms, in dB.

  These different losses have different scales, so make sure to change your learning rate accordingly.
- `batching_strategy`: because different audio clips in a batch have different lengths, they must either be padded to the length of the longest one in a batch, or trimmed to the length of the shortest one in a batch. When `pad` is selected, a loss mask is applied so that the loss on pad frames is not computed. If using `trim`, keep the batch size low.
- `reference_metric` is the metric used to determine early stopping, and which model to save when saving the "best model" at the end of training.
- The `regularization` attributes let you tune how much regularization, if any, is applied to your model during training. Regularization is important, because unregularized models can sometimes have a small number of extremely large coefficients in some activation or weight tensors, which leads to extreme performance loss after quantization.
- The `save_every` attribute controls how often training checkpoints and snapshots are saved. A checkpoint is the state dict of the model during training, and a snapshot comprises the model state, optimizer state, training metrics, and best model state at the time of saving.
- **You can restart a training (after a crash, for example) by providing the path to a training snapshot in the `snapshot_path` attribute.** See [Resume a training](#6-resume-a-training).
- After training, models are saved as .onnx files. The `opset_version` attribute determines which opset is used for the main domain, that is, the ai.onnx domain.
- **If on Windows and encountering crashes during training, try setting `num_dataloader_workers` to 0. PyTorch multiprocessing has been known to cause issues on Windows.**

The parameters of the `training` section are the following:

- `device`: *string*, a valid `torch.device` identifier. Use `cpu` to run your training on CPU, `cuda` to run on GPU, and `cuda:n` to run on a specific GPU.
- `epochs`: *int*, number of epochs to train for.
- `optimizer`: *string*, type of optimizer to use. Must be an optimizer found in the [torch.optim](https://pytorch.org/docs/stable/optim.html) module.
- `optimizer_arguments`: *dict*, passed directly to your chosen PyTorch optimizer. Must contain at least the `lr` key.
- `loss`: *string*, one of `spec_mse`, `wave_mse`, `wave_snr`, or `wave_sisnr`. The latter three require `preprocessing.center` to be `True`, because the PyTorch ISTFT function used during training requires it.
- `batching_strategy`: *string*, one of `trim` or `pad`. See above for a detailed explanation. In general, you should use `pad`. If using `trim`, keep the batch size low.
- `num_dataloader_workers`: *int*, number of CPU workers allocated to dataloaders. Should divide `batch_size`. **If on Windows and encountering crashes during training, set it to 0.**
- `batch_size`: *int*, batch size used to train the model. Keep it low if using the `trim` batching strategy.
- `reference_metric`: *string*, one of `train_loss`, `pesq`, `stoi`, `snr`, `si-snr`. This is the metric used for early stopping, and to pick the "best model" saved at the end of training. All metrics are computed on the validation set; `train_loss` is the MSE between the clean and denoised waveforms of the validation set (lower is better), and the other metrics are better when higher.
- `early_stopping`: *bool*, set to True to enable early stopping.
- `early_stopping_patience`: *int*, if early stopping is enabled, training stops after there has been no improvement to `reference_metric` for `early_stopping_patience` epochs.
- `regularization`: contains various regularization parameters. Some trained models can quantize poorly, and regularizing them during training may help.
  - `weight_clipping_max`: *float*, if set to x, weights are clamped between -x and x at the end of each batch. Leave empty to disable weight clipping.
  - `activation_regularization`: *float*, scale factor to use for activation regularization. Small values are recommended, for example 10e-4. Leave empty to disable activation regularization.
  - `act_reg_layer_types`: *list of str*, if activation regularization is enabled, these types of layers are regularized. Leave empty to regularize all layers in the model.
  - `act_reg_threshold`: *float*, activations below this threshold are not penalized. Leave empty to penalize all activations.
  - `penalty_type`: activation regularization penalty type. Must be `l1` or `l2`.
- `save_every`: *int*, saves a checkpoint and snapshot every n epochs.
- `snapshot_path`: *string*, set this to a previously saved training snapshot to resume training.
- `ckpt_path`: *string*, path to the checkpoints folder, relative to the output directory.
- `logs_filename`: *string*, filename for the training logs CSV file, saved in the `training_logs` folder of the output directory.
- `opset_version`: *int*, version of the main ONNX opset to use when exporting trained models.

## 3. Train your model

Run the following command from the [root folder of the speech enhancement use case](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/speech_enhancement):

```bash
python stm32ai_main.py
```

## 4. Model validation

After each epoch, your model is evaluated on the validation set, which is a subset of the training set.

Five metrics are reported:

- [PESQ (Perceptual Evaluation of Speech Quality)](https://en.wikipedia.org/wiki/Perceptual_Evaluation_of_Speech_Quality)
- [STOI (Short-Time Objective Intelligibility)](https://ieeexplore.ieee.org/document/5495701)
- MSE between the clean and denoised waveforms
- [SNR (Signal-to-Noise Ratio)](https://en.wikipedia.org/wiki/Signal-to-noise_ratio) between the clean and denoised waveforms
- Scale-invariant SNR

## 5. Visualize training results

All training artifacts, figures, and models are saved under the output directory specified in the `hydra` section of the configuration file:

```yaml
hydra:
  run:
    dir: ./experiment_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

By default, the output directory is `speech_enhancement/experiment_outputs/<date_time_of_your_run>/`. Note that this directory does not exist before you run the model zoo at least once.

This directory contains the following files:

- The `.hydra` folder contains Hydra logs.
- The `ckpts` folder contains the model checkpoints saved every `save_every` epochs, named `checkpoint_epoch_<n>.pth`. Each checkpoint is a state dict that can be given as `model_path`, together with `model_name`, to evaluate the PyTorch model or to start another training from these weights.
- The `training_logs` folder contains the training snapshot, a `training_logs.csv` file containing the training and validation metrics, and a `training_metrics.png` figure plotting these metrics.
- The `saved_models` folder contains the output models:
  - `best_trained_model.onnx` is the float model that obtained the best `reference_metric`.
  - `trained_model.onnx` is the float model obtained at the end of training.
  - `<model_name>_<dataset_name>_<input_shape>_float32.pth` is the state dict of the best model. Like the checkpoints, it can be given as `model_path`, together with `model_name`. A copy of the best model in ONNX format is saved under the same name with the `.onnx` extension.
  - When running a chain that includes quantization, this folder also contains the quantized models. See the [quantization guide](quantization.md).
- When running a chain that includes evaluation, the `eval_logs` and `eval_logs_quantized` folders contain the evaluation metrics of the float and quantized models, respectively. See the [evaluation guide](evaluation.md).
- `stm32ai_main.log` is a text log of the events that happened during this run of the model zoo.

## 6. Resume a training

You may want to resume a training that you interrupted or that crashed.

When training a model, a snapshot is periodically saved in the current experiment output directory tree. By default, the snapshot is in the `experiment_outputs/<date-and-time>/training_logs` directory and is named `training_snapshot.pth`.

To resume a training from a snapshot, provide the path to this snapshot in the `snapshot_path` attribute of the `training` section:

```yaml
training:
  snapshot_path: path/to/your/snapshot.pth
```

It is recommended that you restart from the same configuration file that you used for the training you are resuming.

## 7. Run MLflow

MLflow is an API for logging parameters, code versions, metrics, and artifacts while running machine learning code and for visualizing results. To view and examine the results of multiple trainings, run the following command in the `experiment_outputs` directory:

```bash
mlflow ui
```

Then open the given IP address in your browser.
