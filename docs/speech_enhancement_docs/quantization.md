# Speech Enhancement model quantization

This guide shows how to quantize a speech enhancement model using the STM32 model zoo. It uses the CSTR VCTK + DEMAND dataset, colloquially and henceforth referred to as the Valentini dataset.

Speech Enhancement quantization only applies on ONNX models. There is only one available quantizer: the `Onnx_quantizer` from [ONNX Runtime](https://onnxruntime.ai/).
For the shared quantization workflow follow the [STM32 model quantization guide](../common/quantization.md).

The model zoo supports and provides models that operate in the frequency domain, as time-domain models do not perform well when quantized to 8-bit integer precision. Models take magnitude spectrograms as input, and output a mask of the same shape. See the [models guide](models.md) for details on the expected model input and output.

**Float models provided for quantization must have input shape (batch, n_fft // 2 + 1, seq_len), where the batch and seq_len axes have a dynamic length.**

Speech Enhancement YAML examples are available in the public repository:

- **Standard quantization:** [quantization](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/quantization_config.yaml).
- **Chained services including quantization:** [chain_eqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/chain_eqe_config.yaml), [chain_eqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/chain_eqeb_config.yaml), [chain_qd](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/chain_qd_config.yaml), [chain_tqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/chain_tqe_config.yaml) and [chain_tqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/chain_tqeb_config.yaml).
- **User configuration:** [user_config](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/user_config.yaml).


# Speech Enhancement quantization specific parameters

## 1. Prepare the dataset

For quantization, only the noisy training audio files are needed, as the quantization set is sampled from them. Clean audio files are not used. Download and extract the Valentini dataset, or prepare your own dataset, following the [datasets guide](datasets.md). You can also use a separate quantization set, as described in [Quantization setup](#27-quantization-setup).

## 2. Create your configuration file

### 2.1 Overview

The quantization of the model is driven by a configuration file written in the YAML language. You can use the [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/user_config.yaml) or directly update the [quantization_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/quantization_config.yaml) example.

This guide only describes the settings needed to run the quantization service. The list of all the sections of the configuration file is given in the [training guide](training.md).

### 2.2 Operation mode

The `operation_mode` attribute of the configuration file lets you choose which service of the model zoo you want to use (training, evaluation, quantization, deployment, or benchmarking). You can also chain these services together. The available operation modes are listed in the operation modes table of the Speech Enhancement landing page.

For this guide, set `operation_mode` to `quantization`:

```yaml
operation_mode: quantization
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

Since you are running quantization, the GPU is unused, and no figures are displayed. See the [training guide](training.md) for details on this section.

### 2.4 Model settings

Information about the model you wish to quantize is provided in the `model` section of the configuration file. You can only quantize float ONNX models using the model zoo. The training service outputs ONNX model files. If you wish to use your own model, you must first export it to ONNX.

Provide the path to your float model using the `model_path` attribute:

```yaml
model:
  model_path: path/to/your/model.onnx
  input_shape: (1,257)
```

Alternatively, leave `model_path` empty to download the float pretrained model identified by `model_name`, `pretrained_dataset_name`, and `input_shape`, as in [quantization_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/quantization_config.yaml). For quantization, `model_precision` is always `float32`. See the [models guide](models.md) for the list of available pretrained models.

The `input_shape` attribute, in the form (1, `n_fft` // 2 + 1), is used to name the output quantized model files.

**When using custom models, float models provided for quantization must have input shape (batch, n_fft // 2 + 1, seq_len), where the batch and seq_len axes have a dynamic length.**

### 2.5 Dataset specification

Information about the dataset you want to use is provided in the `dataset` section of the configuration file, as shown in the YAML code below.

```yaml
dataset:
  dataset_name: valentini # Or "custom"
  root_folder: /local/datasets/Valentini # Root folder of the Valentini dataset. Only used if dataset_name is "valentini"
  n_speakers: 56 # For Valentini, 28 or 56 speaker dataset. Does nothing if dataset_name is "custom"
  file_extension: '.wav' # Extension of audio files. Valentini dataset uses .wav

  noisy_train_files_path:
```

If you wish to use a quantization set separate from the training set, provide the path to your quantization files in the `quantization` section (see [Quantization setup](#27-quantization-setup)).

For more details on this section, see the [datasets guide](datasets.md).

### 2.6 Audio preprocessing

The `preprocessing` section defines how the noisy audio is transformed into the magnitude spectrograms used to calibrate the quantized model. An example is shown below.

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

For details on what each parameter does, see the [training guide](training.md). Use the same preprocessing parameters as the ones used to train the model.

### 2.7 Quantization setup

The quantization setup is described in the `quantization` section of the configuration file, as illustrated in the example below. A `quantization` section is required in all the operation modes that include a quantization. You still need a `dataset`, `model`, and `preprocessing` section.

```yaml
quantization:
  quantization_type: PTQ # Only post-training quantization (PTQ) is supported

  # N° of samples or fraction of training set to include in quantization set.
  # Leave empty to use the whole training set.
  num_quantization_samples: 100

  # Use the following parameters if using a quantization set different from the training set.
  # If left empty, the noisy files from the training dataset specified in the dataset section will be used.
  noisy_quantization_files_path:

  # STEDGEAI only accepts models with static input shapes.
  # The model zoo will output two models : one with dynamic and one with static input shape.
  # E.g, if the dynamic input shape model has input shape[?, 257, ?]
  # The static shape model will have input shape [1, 257, 40]
  # if static_sequence_length is 40.
  # For deployment, set it to deployment.frames_per_patch + 2 * deployment.lookahead_frames.
  static_sequence_length: 40
  static_axis_name: "seq_len"

  # The following parameters are passed to ONNXruntime's quantize_static function
  granularity : per_channel
  reduce_range: False
  onnx_quant_parameters:
    op_types_to_quantize: ["Add", "Conv", "Relu"] # Op types to quantize. Leave empty to quantize all defaults for the ONNX quantizer.
    calibrate_method: "MinMax" # Calibration method of ONNX quantizer
  onnx_extra_options:
    CalibMovingAverage: True # Add extra quantizer options in this dict.
```

Some comments:

- We recommend you use only a small portion of the training set as the quantization dataset. You can do this using the `num_quantization_samples` attribute.
- If using a custom dataset, pass the path to the noisy files using the `noisy_quantization_files_path` attribute. If this attribute is empty, files are taken from the `noisy_train_files_path` attribute of the `dataset` section.
- **Only models with a static input shape can be deployed on STM32 boards.** However, float models provided for quantization must have input shape (batch, n_fft // 2 + 1, seq_len), where the batch and seq_len axes have a dynamic length. **When quantizing a model, the model zoo outputs two models: one with the dynamic axes preserved, and one with a static input shape (1, n_fft // 2 + 1, `static_sequence_length`). The model with a static input shape is meant for deployment on STM32N6 boards.** To deploy it, set `static_sequence_length` to `frames_per_patch` + 2 * `lookahead_frames`, as described in the [deployment guide](deployment.md).
- `static_axis_name` is the name of the axis corresponding to the sequence length, which should be the last axis. If the model was trained with the model zoo, keep it set to `seq_len`.
- The parameters that follow are passed directly to the `quantize_static()` function of ONNX Runtime. See the [ONNX Runtime quantization source](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/python/tools/quantization/quantize.py#L461) for more details.

The parameters of the `quantization` section are the following:

- `quantization_type`: *string*, must be `PTQ` (post-training quantization).
- `num_quantization_samples`: *int* or *float*, number of samples or fraction of the training set to use as the quantization set. Leave empty to use the whole training set. The samples are drawn using `dataset.random_seed`.
- `noisy_quantization_files_path`: *string*, path to the noisy files of a quantization set separate from the training set. If this attribute is empty, files are taken from the `noisy_train_files_path` attribute of the `dataset` section.
- `static_sequence_length`: *int*, length of the sequence length axis when converting the model to a static input shape. See above for an explanation.
- `static_axis_name`: *string*, name of the sequence length axis. See above for an explanation.
- `export_dir`: *string*, optional. Name of the folder, relative to the output directory, where a copy of the quantized model with a static input shape is saved. Default is `quantized_models`.

**The following parameters are passed directly to the `quantize_static()` function of ONNX Runtime:**

- `granularity`: *string*, can be `per_channel` or `per_tensor`. Default is `per_channel`.
- `reduce_range`: *bool*, if True, weights are quantized to 7 bits instead of 8 bits.
- `onnx_quant_parameters`: *field* of parameters as below:
  - `calibrate_method`: *string*, calibration method used to determine the scale and offset of QDQ layers.
  - `op_types_to_quantize`: *list of str*, ONNX op types to quantize. Leave empty to quantize all ops. **Warning:** Some ONNX ops are not quantized by default unless specified here (for example, LSTM). This behavior is caused by the onnxruntime package. If using an STFT-TCNN, leaving this field empty quantizes every op.
- `onnx_extra_options`: *field*, extra options to pass to `quantize_static()`. Please refer to [advanced ONNX quantization guide](../common/advanced_quantization.md) for detailed description of supported `onnx_extra_options`. See also the [ONNX Runtime quantization source](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/python/tools/quantization/quantize.py#L461). In particular, we recommend keeping `CalibMovingAverage: True`.

To finish, as of now:
**tensor inspection, full auto mixed precision modes, calibration dataset search and AMD-quark Qmn and AdaQuant features are not implemented for Speech Enhancement**

## 3. Quantize your model

Run the following command from the [root folder of the speech enhancement use case](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/speech_enhancement):

```bash
python stm32ai_main.py
```

## 4. Quantization results

The quantized models are saved under the output directory specified in the `hydra` section of the configuration file. By default, the output directory is `speech_enhancement/experiment_outputs/<date_time_of_your_run>/`.

The `saved_models` folder contains:

- `preprocessed_model.onnx`, the preprocessed float model used for quantization. It can safely be ignored.
- `quantized_model_int8.onnx`, the quantized model with a dynamic input shape. Use this model for evaluation.
- `quantized_model_int8_static.onnx`, the quantized model with a static input shape. Use this model for benchmarking and deployment.

A copy of the quantized model with a static input shape is also saved in the `quantized_models` folder (see `export_dir`), with a name of the form `<model_name>_<dataset_name>_<input_shape>_w8a8_ptq.onnx`.

`stm32ai_main.log` is a text log of the events that happened during this run of the model zoo.
