# Speech Enhancement model evaluation

This guide shows how to evaluate a speech enhancement model using the STM32 model zoo. It uses the CSTR VCTK + DEMAND dataset, colloquially and henceforth referred to as the Valentini dataset.

The model zoo allows you to evaluate PyTorch models, float ONNX models, and quantized ONNX models. This guide walks you through all three cases.

The model zoo supports and provides models that operate in the frequency domain: models take magnitude spectrograms as input, and output a mask of the same shape. See the [models guide](models.md) for details on the expected model input and output.

## 1. Prepare the dataset

For evaluation, only a test set is needed: a folder containing the clean test audio files, and a folder containing the corresponding noisy test audio files. Download and extract the Valentini dataset, or prepare your own dataset, following the [datasets guide](datasets.md).

## 2. Create your configuration file

### 2.1 Overview

The evaluation of the model is driven by a configuration file written in the YAML language. You can use the [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/user_config.yaml) file located in the [root folder of the speech enhancement use case](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/speech_enhancement), or directly update the [evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/evaluation_config.yaml) example.

This guide only describes the settings needed to run the evaluation service. The list of all the sections of the configuration file is given in the [training guide](training.md).

### 2.2 Operation mode

The `operation_mode` attribute of the configuration file lets you choose which service of the model zoo you want to use (training, evaluation, quantization, deployment, or benchmarking). You can also chain these services together. The available operation modes are listed in the operation modes table of the Speech Enhancement landing page.

For this guide, set `operation_mode` to `evaluation`:

```yaml
operation_mode: evaluation
```

### 2.3 General settings

The first section of the configuration file is the `general` section that provides information about your project.

```yaml
general:
  project_name: speech_enhancement_project
  logs_dir: logs # Name of the directory where logs are saved
  saved_models_dir: saved_models # Name of the directory where models are saved
  gpu_memory_limit: 0.5 # Fraction of GPU's memory to use.
  display_figures: True # Set to True to display figures. Figures are saved even if set to False.
```

Since you are running an evaluation, no model is saved, and the GPU is only used when evaluating a PyTorch model. ONNX model evaluation only runs on CPU. See the [training guide](training.md) for details on this section.

### 2.4 Model settings

Information about the model you wish to evaluate is provided in the `model` section of the configuration file. You can evaluate PyTorch models and ONNX models (both float and quantized).

**ONNX model.** Provide the path to the model using the `model_path` attribute. This works for both quantized and float models. The other attributes of the `model` section and the `model_specific` section are ignored.

```yaml
model:
  model_path: path/to/your/model.onnx
```

**PyTorch model.** Provide the path to a PyTorch checkpoint (state dict) with a `.pt`, `.pth`, or `.pth.tar` extension using the `model_path` attribute, together with the `model_name` attribute and the `model_specific` section. A model of the architecture given by `model_name` is built with the `model_specific` parameters, and the weights in the checkpoint are loaded into the model before evaluation. The checkpoint must be compatible with the specified `model_name` and `model_specific` attributes. The checkpoints produced by the training service are described in the [training guide](training.md).

```yaml
model:
  model_name: stft_tcnn_medium_sigmoid
  model_path: path/to/your/checkpoint.pth

model_specific:
  # Parameters specific to your model type, e.g. n_blocks, tcn_latent_dim for STFT-TCNN
  n_blocks: 2
  num_layers: 3
  in_channels: 257
  tcn_latent_dim: 512
  init_dilation: 2
  mask_activation: "sigmoid"
```

See the [models guide](models.md) for the available architectures and their `model_specific` parameters.

**Pretrained model.** If `model_path` is left empty, the model zoo downloads the pretrained model identified by `model_name`, `pretrained_dataset_name`, `input_shape`, and `model_precision`. This is the configuration used in [evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/evaluation_config.yaml):

```yaml
model:
  model_name: stft_tcnn_medium_sigmoid
  input_shape: (1,257)
  model_precision: w8a8_ptq
```

See the [models guide](models.md) for the list of available pretrained models.

### 2.5 Dataset specification

Information about the dataset you want to use is provided in the `dataset` section of the configuration file, as shown in the YAML code below.

```yaml
dataset:
  dataset_name: valentini # Or "custom"
  root_folder: /local/datasets/Valentini # Root folder of the Valentini dataset. Only used if dataset_name is "valentini"
  n_speakers: 56 # For Valentini, 28 or 56 speaker dataset. Does nothing if dataset_name is "custom"
  file_extension: '.wav' # Extension of audio files. Valentini dataset uses .wav

  # Leave empty to include all samples.
  # You can set it to a specific n° of samples (integer),
  # or a fraction (float) of the test set.
  num_test_samples:  # N° of samples or fraction of test set to include in test set
  random_seed: 42 # Required. Seed used to split the training/validation sets and to sample clips, including the quantization set.

  # The following parameters are to be used for custom datasets.
  # You can leave them empty if dataset_name is "valentini", and the default paths will be used.
  clean_test_files_path:
  noisy_test_files_path:
```

If using a custom dataset, you only need to provide `clean_test_files_path` and `noisy_test_files_path`.

You can choose to run evaluation only on a select number of samples, or on a fraction of the test set, by using the `num_test_samples` attribute.

For more details on this section, see the [datasets guide](datasets.md).

### 2.6 Audio preprocessing

The `preprocessing` section defines how the noisy audio is transformed into the magnitude spectrogram given as input to the model. An example is shown below.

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

**Important:** Currently, only the `LibrosaSpecPipeline` pipeline type is supported. Other pipelines are present in [freq_pipeline.py](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/pt/src/preprocessing/freq_pipeline.py), but they are not supported by the rest of the code in the model zoo.

For details on what each parameter does, see the [training guide](training.md).

Different models are trained using different sets of preprocessing parameters, and using different ones may lead to poor performance. Use the same preprocessing parameters as the ones used to train the model. The [training guide](training.md) explains how to retrieve the configuration files used to train the pretrained models provided in the ST Edge AI Model Explorer.

### 2.7 Evaluation setup

The evaluation setup is described in the `evaluation` section of the configuration file, as illustrated in the example below.

```yaml
evaluation:
  logs_path: eval_logs/ # Path to evaluation logs, relative to the output directory
  device: "cuda:0" # Only used when evaluating PyTorch models.
  # If evaluating models with a fixed sequence length axis length, set the following parameter
  # to the length of the axis. E.g. if input shape is [1, 257, 20], set fixed_sequence_length to 20.
  # If evaluating models with a dynamic sequence length axis, leave empty.
  fixed_sequence_length:
```

Some comments:

- `device` is only used when evaluating a float PyTorch model, as ONNX inference only runs on CPU.
- `fixed_sequence_length` is used when evaluating an ONNX model with a static sequence length axis (the last axis, as tensors are expected to be of shape (batch, n_fft // 2 + 1, sequence_length)). If you train a model using the model zoo, the output models have a dynamic sequence length axis, that is, they accept tensors of any sequence length as input.
- When quantizing a model using the model zoo, you receive as output both a quantized model with a dynamic sequence length axis, and one with a static sequence length axis.

**We recommend you evaluate the model with a dynamic sequence length axis, and use the model with a static sequence length axis only for deployment.** To evaluate a model with a dynamic sequence length axis, leave `fixed_sequence_length` empty.

**Important: If you evaluate a model with a static sequence length axis, clips are trimmed or padded to that sequence length. This can heavily skew evaluation results, meaning that the results may not be representative.**

The parameters of the `evaluation` section are the following:

- `logs_path`: *string*, path of the folder where the evaluation logs are saved, relative to the output directory.
- `device`: *string*, PyTorch device to use for evaluating a PyTorch model. It is ignored when evaluating an ONNX model.
- `fixed_sequence_length`: *int*, if evaluating a model with a static input shape, length of the sequence length axis. See above for a detailed explanation. We strongly recommend evaluating models with a dynamic input shape instead of models with a static input shape, which should only be used for deployment.

## 3. Evaluate your model

Run the following command from the [root folder of the speech enhancement use case](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/speech_enhancement):

```bash
python stm32ai_main.py
```

## 4. Evaluation metrics

After evaluation, five metrics are reported:

- [PESQ (Perceptual Evaluation of Speech Quality)](https://en.wikipedia.org/wiki/Perceptual_Evaluation_of_Speech_Quality)
- [STOI (Short-Time Objective Intelligibility)](https://ieeexplore.ieee.org/document/5495701)
- MSE between the clean and denoised waveforms
- [SNR (Signal-to-Noise Ratio)](https://en.wikipedia.org/wiki/Signal-to-noise_ratio) between the clean and denoised waveforms
- Scale-invariant SNR

## 5. Visualize evaluation results

All evaluation metrics and results are saved under the output directory specified in the `hydra` section of the configuration file:

```yaml
hydra:
  run:
    dir: ./experiment_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

By default, the output directory is `speech_enhancement/experiment_outputs/<date_time_of_your_run>/`. Note that this directory does not exist before you run the model zoo at least once.

This directory contains the following files:

- The `.hydra` folder contains Hydra logs.
- The `eval_logs` or `eval_logs_quantized` folder, depending on whether a float or quantized model was evaluated. When both models are evaluated (that is, when running a chain), both folders are present. Each folder contains:
  - `metrics_dict.json`, which contains the average evaluation metrics on the test set.
  - `detailed_metrics.csv`, which contains the evaluation metrics on each individual clip, which you can use to compute further statistics.
- `stm32ai_main.log` is a text log of the events that happened during this run of the model zoo.

You can also use MLflow to view and examine the results of multiple runs, run the following command in the `experiment_outputs` directory:

```bash
mlflow ui
```
Then open the given IP address in your browser.
