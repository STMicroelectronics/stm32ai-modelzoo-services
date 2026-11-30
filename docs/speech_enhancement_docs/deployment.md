# Speech Enhancement model deployment

This guide shows how to deploy a quantized ONNX speech enhancement model on an STM32N6 board. It also explains how to deploy a pretrained model from the [ST Edge AI Model Explorer](models.md) directly on your STM32N6 target board.

In this version, only deployment on the [STM32N6570-DK](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html) is supported.

We strongly recommend following the [training guide](training.md) and the [quantization guide](quantization.md) first.

Once your model is deployed, it directly denoises audio acquired from the on-board microphone. You can also enable and disable the denoiser to compare the denoised and the raw audio.

**Important: You need headphones, preferably closed-back, with a 3.5 mm jack connector to listen to the output of the model.**

## 1. Before you start

### 1.1 Hardware setup

The [STM32 C application](https://github.com/STMicroelectronics/STM32N6-GettingStarted-Audio/blob/main/README.md) runs on the [STM32N6570-DK](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html) STMicroelectronics evaluation kit board. The current version of the application code only supports this board and the usage of the on-board digital microphone.

The application code is located in the `application_code/audio/STM32N6` folder. If it is delivered as a submodule, initialize it from the repository root:

```bash
git submodule update --init application_code/audio/STM32N6
```

### 1.2 Software requirements

You can use the [ST Edge AI Model Bench](https://edgeai.st.com/model-bench) to access the STEdgeAI Core functionalities without installing the software. This requires an internet connection and a free account. Alternatively, you can install [STEdgeAI Core](https://www.st.com/en/development-tools/stedgeai-core.html) locally. In addition, you also need to install [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) to build the embedded project.

For local installation:

- Download and install [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html).
- If you opt to use [STEdgeAI Core](https://www.st.com/en/development-tools/stedgeai-core.html) locally, download it, then run the installer.

Detailed installation instructions are available in this [wiki article](https://wiki.st.com/stm32mcu/index.php?title=AI:How_to_install_STM32_model_zoo).

### 1.3 Specifications

- `serie`: STM32N6
- `board`: STM32N6570-DK
- `IDE`: GCC

## 2. YAML file configuration

The deployment of the model is driven by a configuration file written in the YAML language. You can use the [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/user_config.yaml) file located in the [root folder of the speech enhancement use case](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/speech_enhancement), or directly update the [deployment_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/deployment_config.yaml) example. To quantize a float model and deploy it in a single run, use the `chain_qd` operation mode with the [chain_qd_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/chain_qd_config.yaml) example.

This guide only describes the settings needed to deploy a model. The list of all the sections of the configuration file is given in the [training guide](training.md).

In this guide, a quantized [STFT-TCNN in the ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models) pretrained on the CSTR VCTK + DEMAND dataset, colloquially referred to as the Valentini dataset, is deployed. You can copy the `preprocessing` section from the configuration file provided with the pretrained model to your own configuration file, to ensure you have the correct audio preprocessing parameters.

### 2.1 Operation mode

The `operation_mode` attribute of the configuration file lets you choose which service of the model zoo you want to use (training, evaluation, quantization, deployment, or benchmarking). You can also chain these services together. The available operation modes are listed in the operation modes table of the Speech Enhancement landing page.

For this guide, set `operation_mode` to `deployment`:

```yaml
operation_mode: deployment
```

### 2.2 General settings

The first section of the configuration file is the `general` section that provides information about your project.

```yaml
general:
  project_name: speech_enhancement_project
  logs_dir: logs # Name of the directory where logs are saved
  saved_models_dir: saved_models # Name of the directory where models are saved
  gpu_memory_limit: 0.5 # Fraction of GPU's memory to use.
  display_figures: True # Set to True to display figures. Figures are saved even if set to False.
```

Here, since no model is saved, the GPU is unused, and no figure is created, only `project_name` and `logs_dir` are used.

### 2.3 Select your model

Select the model you would like to deploy by filling in the `model` section of the configuration file:

```yaml
model:
  model_path: path/to/your/model.onnx
```

Alternatively, leave `model_path` empty to deploy a pretrained model from the ST Edge AI Model Explorer, as in [deployment_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/deployment_config.yaml):

```yaml
model:
  model_name: stft_tcnn_medium_sigmoid
  input_shape: (1,257,40)
  model_precision: w8a8_ptq
```

See the [models guide](models.md) for the list of available pretrained models.

**Important: Float models cannot be deployed on STM32N6. Your model needs to be int8 quantized for deployment.**

**Very important: Make sure your model has a static input shape. STEdgeAI does not handle models with a dynamic input shape.** When quantizing a model with the model zoo, use the quantized model with a static input shape, `quantized_model_int8_static.onnx`. See [Configuring the deployment section](#26-configuring-the-deployment-section) for details on the input shape requirements.

The `convlstm` architecture cannot currently be deployed.

### 2.4 Audio preprocessing

The general flow of inference is the following: a complex spectrogram of the noisy audio is computed by performing a Short-Time Fourier Transform, and the corresponding magnitude spectrogram is given as input to the model.

The model outputs a mask of the same shape as its input, and this mask is applied to the complex spectrogram. The masked complex spectrogram is then transformed back to the time domain by inverse STFT. This gives us the denoised time-domain signal.

You can additionally choose whether or not to peak normalize your audio data, and which preprocessing pipeline to use.

This preprocessing pipeline is replicated in C code on the STM32 target, but inference works a little differently. Because the model must run in real time, the entire signal is not processed at once as in Python. Instead, chunks of contiguous spectrogram frames, called "patches", are processed with some overlap between patches. This allows the model to "look ahead" a few frames, and smooths over some of the boundary artifacts of a convolutional model. These differences are explained in [Configuring the deployment section](#26-configuring-the-deployment-section).

You need a `preprocessing` section, even though no data is preprocessed on the host. The parameters in this section are used to create look-up tables that are used by the C application to preprocess data on the board in real time, and to parametrize the preprocessing library used in the C application. An example is shown below.

```yaml
preprocessing:
  pipeline_type: LibrosaSpecPipeline # Do not change
  peak_normalize: False
  sample_rate: 16000
  n_fft: 512
  hop_length: 160
  win_length: 400
  window: hann
  center: True
  power: 1
```

**Important:** Currently, only the `LibrosaSpecPipeline` pipeline type is supported. Other pipelines are present in [freq_pipeline.py](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/pt/src/preprocessing/freq_pipeline.py), but they are not supported in the on-board application code. **For now, only a 16 kHz sampling rate is supported for deployment on STM32N6.**

For details on what each parameter does, see the [training guide](training.md).

Different models are trained using different sets of preprocessing parameters, and using different ones may lead to poor performance. The [training guide](training.md) explains how to retrieve the configuration files used to train the pretrained models provided in the ST Edge AI Model Explorer.

### 2.5 Configuring the tools section

Next, configure the `tools` section in your configuration file. This section covers the usage of the STEdgeAI tool, which benchmarks models and converts them to C code.

To convert your model to C code, you can either use the [ST Edge AI Model Bench](https://edgeai.st.com/model-bench), which requires an account, or use the local versions of STEdgeAI and STM32CubeIDE you installed earlier.

```yaml
tools:
  stedgeai:
    optimization: balanced
    on_cloud: True
    path_to_stedgeai: C:/ST/STEdgeAI/<x.y>/Utilities/windows/stedgeai.exe
  path_to_cubeIDE: C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE/stm32cubeide.exe
```

- `optimization`: *string*, optimization used to generate the C model. Options: `balanced`, `time`, `ram`.
- `on_cloud`: *bool*, set to True to use the [ST Edge AI Model Bench](https://edgeai.st.com/model-bench) to benchmark and convert models. You need an account on ST Edge AI Model Bench, and you are prompted for your credentials at runtime. If you use ST Edge AI Model Bench, you do not need to set the next two parameters.
- `path_to_stedgeai`: *path* to the `stedgeai` executable file. Only used if `on_cloud` is set to False.
- `path_to_cubeIDE`: *path* to the STM32CubeIDE executable file. Only used if `on_cloud` is set to False.

### 2.6 Configuring the deployment section

Finally, configure the `deployment` section of your configuration file, as in the example below.

```yaml
deployment:
  frames_per_patch: 30 # Number of frames per inference

  # Number of lookahead and lookback frames.
  # MAKE SURE YOUR MODEL HAS INPUT SHAPE (1, n_fft // 2 + 1, frames_per_patch + 2*lookahead_frames) BEFORE DEPLOYING
  lookahead_frames: 5

  # After denoising is applied, any patches with power less than
  # output_silence_threshold dB get silenced completely.
  # This also applies when disabling the denoiser using the button on the board.
  # In dB. A higher number means a stricter filtering. -100 disables the filtering.
  output_silence_threshold: -50

  # Path to the C application, relative to the speech_enhancement folder.
  c_project_path: ../application_code/audio/STM32N6/
  IDE: GCC
  verbosity: 1
  hardware_setup:
    serie: STM32N6
    board: STM32N6570-DK
  build_conf : "BM" # this is the default configuration
  # build_conf : "BM_LP"
```

A few comments:

- The `frames_per_patch` attribute corresponds to how many spectrogram frames are denoised per inference on the board. How much time this represents depends on your preprocessing parameters. For example, with a sampling rate of 16000 and a hop length of 160 (corresponding to 10 ms), and a `frames_per_patch` value of 30, one inference is done every 300 ms. In turn, this induces a 300 ms delay between audio acquisition and denoised audio playback.
- The model is allowed to look ahead a few frames into the future, to attenuate patch boundary artifacts on its output. It is also allowed to look the same number of frames into the past. This number of lookahead frames is controlled by the `lookahead_frames` attribute. If you reduce this attribute too much, or if your model's receptive field increases, you may see the patch boundary artifacts appear again.
- The total length of a patch fed to the model during inference is equal to `frames_per_patch + 2*lookahead_frames`. Using the values in the above example, each patch contains 40 frames (30 + 5*2). One inference is still done every 300 ms, but the induced delay is 400 ms.

**Very important: Make sure your model's input shape is compatible with these parameters. Your model's input shape must be (1, n_fft // 2 + 1, frames_per_patch + 2 * lookahead_frames).** If you quantize your model using the model zoo, set the `static_sequence_length` attribute to `frames_per_patch` + 2 * `lookahead_frames`. See the [quantization guide](quantization.md) for additional details. If this is not respected, glitches will occur, as patch overlap will not happen properly.

- Before audio is output by the board, a threshold (in dB) is applied. If the mean power of a patch is below this threshold, the patch is silenced, that is, the whole output buffer is set to 0. The `output_silence_threshold` attribute controls this threshold. A higher number increases the strictness of this filter: 0 filters everything, and -100 disables the filtering. Note that this filter remains on even when the denoising model is disabled.

The parameters of the `deployment` section are the following:

- `frames_per_patch`: *int*, number of STFT frames processed per model inference. See above.
- `lookahead_frames`: *int*, number of look-ahead and look-back frames given to the model per inference. See above for a detailed explanation.
- `output_silence_threshold`: *negative int*, silence threshold applied to the board audio output, in dB. 0 filters everything, and -100 disables filtering. Note that this filter is present even when the denoiser is deactivated using the button on the board.
- `c_project_path`: *path* to the C application. Should point to the `application_code/audio/STM32N6` folder, relative to the speech enhancement folder.
- `IDE`: toolchain to use to compile the C application. Should be `GCC`.
- `verbosity`: verbosity of the compiler.
- `hardware_setup`: series and board on which to deploy the model. Currently, only the STM32N6570-DK board is supported.
- `build_conf`: build configuration. `BM` is the default configuration, and `BM_LP` is also available. We recommend using the default configuration.

## 3. Running deployment

### 3.1 Attach the board

To build the project and flash the target board, connect an STM32N6570-DK to your computer using the USB-C port on the board.

**There are two ports on the board. Use the STLINK port.**

**Important: Before flashing your board, you must set the two jumpers at the top right of the board to the right, and then power cycle your board (disconnect and reconnect it from the computer).**

### 3.2 Run stm32ai_main.py

Once your configuration file is properly configured, run the following command from the [root folder of the speech enhancement use case](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/speech_enhancement):

```bash
python stm32ai_main.py
```

This generates the C code, copies the model files in the STM32 application C project, builds the C project, and flashes the board.

**Very important: Once your board is flashed, switch the jumpers at the top right of the board to the left, and power cycle your board (disconnect and reconnect it to your computer).**

If done correctly and the board was properly flashed, LED1 at the bottom left of the board should flash green.

## 4. Results on the board

Plug your headphones into the 3.5 mm jack on the board to listen to the results.

**Press the USER1 button (second blue button from the top, on the right of the board) to disable or enable the denoiser.**

We recommend you play around with enabling and disabling the denoiser to hear the difference. The raw output from the microphone is quite noisy, even in silence.

## 5. Limitations

Some speech enhancement models, including those in the ST Edge AI Model Explorer, are not trained to evaluate the level of noise of their input. Therefore, they only perform well at SNRs that they have seen during training. If you trained a model in the zoo using the Valentini dataset, your model has not seen SNRs below 0 dB during training, and so performs poorly in these cases.

You can see this phenomenon for yourself by playing some loud noise, and then moving your voice closer to and farther from the board: once you get close enough, the model denoises well, but once you move away sufficiently, it gets much worse.

## 6. Restrictions

- In this version, application code for deployment is only supported on the [STM32N6570-DK](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html).
- Only models quantized with int8 weights and activations are supported.
