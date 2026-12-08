# Audio Event Detection STM32 model deployment

This guide shows how to deploy your pre-trained TFLite or ONNX QDQ audio event detection (AED) models on an STM32 board using STEdgeAI.

In addition, this guide explains how to deploy a model from the [ST Edge AI Model Explorer](models.md) directly on your STM32 target board. In this version, deployment on the [B-U585I-IOT02A](https://www.st.com/en/evaluation-tools/b-u585i-iot02a.html), [STM32N6570-DK](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html), [NUCLEO-U3C5ZI-Q](https://www.st.com/en/evaluation-tools/nucleo-u3c5zi-q.html) and [STM32H7P5I-DK](https://www.st.com/en/evaluation-tools/stm32h7p5i-dk.html) boards is supported. If running on the NUCLEO-U3C5ZI-Q, you additionally require the [X-NUCLEO-IKS02A1](https://www.st.com/en/evaluation-tools/x-nucleo-iks02a1.html) expansion board, as the NUCLEO-U3C5ZI-Q does not come with a microphone.

Deployment on the NUCLEO-U3C5ZI-Q supports the use of the board's HSP feature: it is enabled by default to accelerate both the model and the preprocessing. See [Deployment section](#26-deployment-section) for more details.

Deployment on the STM32H7P5I-DK runs the model on the Neural-ART accelerator and uses the HSP to accelerate the preprocessing. It has additional software requirements: see [Specific instructions for STM32H7P5I-DK](#27-specific-instructions-for-stm32h7p5i-dk).

## 1. Before you start

See the [models guide](models.md) for the AED models available in the ST Edge AI Model Explorer and their results.

### 1.1 Hardware setup

The STM32 C application runs on one of the following STMicroelectronics evaluation boards:

- [B-U585I-IOT02A](https://www.st.com/en/evaluation-tools/b-u585i-iot02a.html), with the [STM32U5 application](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/application_code/sensing/STM32U5/README.md). This is the same application code used to deploy Human Activity Recognition models.
- [STM32N6570-DK](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html), with the [STM32N6 application](https://github.com/STMicroelectronics/STM32N6-GettingStarted-Audio).
- [NUCLEO-U3C5ZI-Q](https://www.st.com/en/evaluation-tools/nucleo-u3c5zi-q.html), with the [STM32U3 application](https://github.com/STMicroelectronics/STM32U3-GettingStarted-AudioEventDetection).
- STM32H7P5I-DK, with the [STM32H7P application](https://github.com/STMicroelectronics/STM32H7P-GettingStarted-AudioEventDetection/).

The current version of the application code only supports the digital microphone on the B-U585I-IOT02A and STM32N6570-DK boards, the onboard MP23DB01HP MEMS microphone on the STM32H7P5I-DK, and the [X-NUCLEO-IKS02A1](https://www.st.com/en/evaluation-tools/x-nucleo-iks02a1.html) expansion board on the NUCLEO-U3C5ZI-Q.

See the [application code README](../../application_code/README.md), or consult the individual READMEs in each submodule for more information.

### 1.2 Software requirements

You can use the [ST Edge AI Model Bench](https://edgeai.st.com/model-bench) to access the STEdgeAI functionalities without installing the software. This requires an internet connection and a free account. Alternatively, you can install [STEdgeAI Core](https://www.st.com/en/development-tools/stedgeai-core.html) locally. In addition, you also need to install [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) to build the embedded project.

For a local installation:

- Download and install [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) (latest version).
- Download and install [STEdgeAI Core](https://www.st.com/en/development-tools/stedgeai-core.html).

Deployment on the STM32H7P5I-DK requires a local installation of STEdgeAI Core (ST Edge AI Model Bench is not supported for this board), as well as additional build and flashing tools. See [Specific instructions for STM32H7P5I-DK](#27-specific-instructions-for-stm32h7p5i-dk).

### 1.3 Specifications

- `serie`: STM32U5, STM32N6, STM32U3 or STM32H7
- `board`: B-U585I-IOT02A, STM32N6570-DK, NUCLEO-U3C5ZI-Q or STM32H7P5I-DK
- `hsp`: 4096 if using NUCLEO-U3C5ZI-Q, None otherwise
- `IDE`: GCC
- `quantization_input_type`: int8
- `quantization_output_type`: float

## 2. YAML file configuration

The deployment of the model is driven by a configuration file written in the YAML language. This configuration file is called [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/user_config.yaml) and is located in the use case directory. Ready-to-use examples are also available for each board:

- [deployment_u5_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/config_file_examples/deployment_u5_config.yaml) for B-U585I-IOT02A.
- [deployment_n6_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/config_file_examples/deployment_n6_config.yaml) for STM32N6570-DK.
- [deployment_u3_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/config_file_examples/deployment_u3_config.yaml) for NUCLEO-U3C5ZI-Q.
- [deployment_h7p_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/config_file_examples/deployment_h7p_config.yaml) for STM32H7P5I-DK.

This guide only describes enough settings for you to be able to deploy a pretrained model from the ST Edge AI Model Explorer. See the [training guide](training.md) and the [datasets guide](datasets.md) for more information on the configuration file.

Pretrained model information can be found in the [models guide](models.md). Each model has its own subfolder in the ST Edge AI Model Explorer, and each of these subfolders has a copy of the configuration file used to train the model. You can copy the `preprocessing` and `feature_extraction` sections to your own configuration file, to ensure you have the correct preprocessing parameters.

In this guide, we deploy a quantized [Yamnet-256 in the ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models) that has been trained on ESC-10 using transfer learning.

### 2.1 Operation mode and model

Set `operation_mode` to `deployment`, and set the `model_path` attribute of the `model` section to the path of the model you want to deploy:

```yaml
operation_mode: deployment

general:
  project_name: myproject           # Project name. Optional, defaults to "<unnamed>".
  logs_dir: logs                    # Name of the directory where log files are saved. Optional, defaults to "logs".
  saved_models_dir: saved_models    # Name of the directory where model files are saved. Optional, defaults to "saved_models".
  global_seed: 120                  # Seed used to seed random generators (an integer). Optional, defaults to 120.
  gpu_memory_limit: 5               # Maximum amount of GPU memory in GBytes that TensorFlow may use (an integer).

model:
  model_path: <path_to_your_tflite_or_onnx_file>
```

The model file must be a quantized TFLite model (`.tflite`) or ONNX QDQ model (`.onnx`). Instead of `model_path`, you can also select a pretrained model of the ST Edge AI Model Explorer by name, as done in the example configuration files, see the [models guide](models.md#26-using-a-pretrained-checkpoint-by-name).

### 2.2 Dataset configuration

Information about the dataset is provided in the `dataset` section of the configuration file, as shown in the YAML code below.

```yaml
dataset:
  dataset_name: esc10 # Name of the dataset. Use 'esc10' for ESC-10, 'fsd50k' for FSD50K and 'custom' for any other dataset
  class_names: ['dog', 'chainsaw', 'crackling_fire', 'helicopter', 'rain', 'crying_baby', 'clock_tick', 'sneezing', 'rooster', 'sea_waves'] # Names of the classes your model was trained on
  # Must be included when deploying as well.
  file_extension: '.wav' # File extension of the audio files
  use_garbage_class: False # See the "Out-of-distribution sample detection" section
  n_samples_per_garbage_class: 2 # See the "Out-of-distribution sample detection" section
  expand_last_dim: True
  seed: 120 # Optional, there is a default seed
  to_cache: True
  shuffle: True
```

When deploying, you do not need to provide paths to any dataset. However, you do need to provide the `class_names` used during training, as there is no dataset to infer them from. Beware, the class names are sorted alphabetically before being passed to the board. If you deploy a model trained outside the zoo, this may cause the displayed classes on the board to be wrong.

**IMPORTANT**: if you set `use_garbage_class` to True when training your model, you MUST also set it to True when deploying it.

For more details on this section, see the [datasets guide](datasets.md) and [Out-of-distribution sample detection](#3-out-of-distribution-sample-detection).

### 2.3 Audio temporal domain preprocessing

When performing AED, it is customary to perform some preprocessing directly on the input waveform in the temporal domain before doing any feature extraction in the frequency domain, such as converting the waveform into a spectrogram.

When a model is deployed, audio is acquired directly from the microphone, and processed into spectrogram patches on the fly. The temporal domain preprocessing that happens on the board happens at sensor level, and cannot be piloted from the model zoo. The only temporal domain parameter from the zoo that has any impact on the board is the `target_rate` parameter, which sets the sampling rate (in Hz) of the on-board microphone. The only valid values are `16000` and `48000`. On the STM32H7P5I-DK, the application acquires audio at 16 kHz, so `target_rate` must be set to `16000`.

An example of the `preprocessing` section is shown below:

```yaml
preprocessing:
  min_length: 1 # Not used for deployment
  max_length : 10 # Not used for deployment
  target_rate: 16000 # Must be either 16000 or 48000 if deploying on a STM32 board
  top_db: 60 # Not used for deployment
  frame_length: 3200 # Not used for deployment
  hop_length: 3200 # Not used for deployment
  trim_last_second: False # Not used for deployment
  lengthen : 'after' # Not used for deployment
```

For more details on what each parameter does, see [Audio temporal domain preprocessing](training.md#25-audio-temporal-domain-preprocessing) in the training guide.

### 2.4 Audio feature extraction (frequency domain preprocessing)

In a typical AED pipeline, once the temporal domain preprocessing has been performed on the input waveform, it is usually converted to a frequency-domain representation, such as a mel-spectrogram or an array of MFCC coefficients, and the model is trained on this representation.

At inference time on the board, audio is converted to spectrogram patches. Each patch is then fed as input to the model in real time.

The C library that handles the conversion of audio PCM samples to spectrogram patches on the board requires several parameters and look-up tables. These parameters are read from the configuration file, used to compute the necessary look-up tables, and then copied to the C application that is deployed on the board. This is why the `preprocessing` and `feature_extraction` sections are needed even though no data is being preprocessed by the model zoo.

Therefore, unlike the previous section, nearly all parameters in this section impact how audio is preprocessed on the board. It is critical to model performance that these parameters are the same ones that were used to train the model you are trying to deploy.

An example of the `feature_extraction` section is shown below:

```yaml
feature_extraction:
  patch_length: 96
  n_mels: 64
  overlap: 0.25 # Not used during deployment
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

For more details on what each parameter does, see [Audio feature extraction](training.md#26-audio-feature-extraction-frequency-domain-preprocessing) in the training guide.

Different models are trained using different sets of preprocessing and feature extraction parameters, and using different ones may lead to poor performance. See [Using an available configuration file](training.md#using-an-available-configuration-file) for instructions on how to retrieve the configuration files used to train the pretrained models provided in the ST Edge AI Model Explorer.

### 2.5 Tools section

Next, configure the `tools` section of your configuration file. This section covers the usage of STEdgeAI, which converts your model to C code.

To convert your model to C code, you can either use the [ST Edge AI Model Bench](https://edgeai.st.com/model-bench) (requires an account), or use the local versions of STEdgeAI Core and STM32CubeIDE you installed earlier.

If you want to use ST Edge AI Model Bench, set the `on_cloud` attribute to True, as in the example below. If using ST Edge AI Model Bench, you do not need to specify paths to STEdgeAI Core or STM32CubeIDE. ST Edge AI Model Bench is not supported for deployment on the STM32H7P5I-DK: set `on_cloud` to False and provide `path_to_stedgeai` and `path_to_cubeIDE`.

```yaml
tools:
  stedgeai:
    optimization: balanced
    on_cloud: True
    path_to_stedgeai: C:/ST/STEdgeAI/<x.y>/Utilities/windows/stedgeai.exe
  path_to_cubeIDE: C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE/stm32cubeide.exe
```

For more details on what each parameter does, see the [benchmarking guide](benchmarking.md#1-aed-specific-settings).

### 2.6 Deployment section

Finally, configure the `deployment` section of your configuration file. There is one C application for each supported board. **Make sure you choose the correct application code path for the board you want to deploy on.** You only need to specify the path to one of these applications in `c_project_path`.

For deployment on B-U585I-IOT02A:

```yaml
deployment:
  c_project_path: ../application_code/sensing/STM32U5
  IDE: GCC
  verbosity: 1
  hardware_setup:
    serie: STM32U5
    board: B-U585I-IOT02A
  unknown_class_threshold: 0.5 # Threshold used for OOD detection. Mutually exclusive with use_garbage_class
                               # Set to 0 to disable. To enable, set to any float between 0 and 1.
  build_conf: debug
```

For deployment on STM32N6570-DK:

```yaml
deployment:
  c_project_path: ../application_code/audio/STM32N6
  IDE: GCC
  verbosity: 1
  hardware_setup:
    serie: STM32N6
    board: STM32N6570-DK
  build_conf : "BM" # this is default configuration
  # build_conf : "FREERTOS"
  # build_conf : "BM_LP"
  # build_conf : "FREERTOS_LP"
  unknown_class_threshold: 0.5 # Threshold used for OOD detection. Mutually exclusive with use_garbage_class
                               # Set to 0 to disable. To enable, set to any float between 0 and 1.
```

For deployment on NUCLEO-U3C5ZI-Q:

```yaml
tools:
  stedgeai:
    optimization: balanced
    on_cloud: False
    path_to_stedgeai: C:/ST/STEdgeAI/<x.y>/Utilities/windows/stedgeai.exe
    hsp: 4096 # Set to None to disable HSP for the model. Only 4096 or None are supported for now.
  path_to_cubeIDE: C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE/stm32cubeide.exe

deployment:
  c_project_path: ../application_code/audio/STM32U3
  IDE: GCC
  verbosity: 1
  hardware_setup:
    serie: STM32U3
    board: NUCLEO-U3C5ZI-Q
  unknown_class_threshold: 0.5 # Threshold used for OOD detection. Mutually exclusive with use_garbage_class
                               # Set to 0 to disable. To enable, set to any float between 0 and 1.
  build_conf: Debug # Use "Debug" to enable HSP for preprocessing, and use "Debug_No_HSP" to disable HSP for preprocessing.
```

**NOTE:** The C application on the NUCLEO-U3C5ZI-Q uses the board's HSP feature. By default, this feature is used to accelerate both the model AND the preprocessing. You can change this behavior by editing your configuration file. Setting `hsp` under `tools.stedgeai` to `None` disables HSP usage for the model, and setting `build_conf` to `Debug_No_HSP` disables HSP usage for the preprocessing.

For deployment on STM32H7P5I-DK:

```yaml
tools:
  stedgeai:
    optimization: balanced
    on_cloud: False # Only local deployment is supported on STM32H7P5I-DK
    path_to_stedgeai: C:/ST/STEdgeAI/<x.y>/Utilities/windows/stedgeai.exe
  path_to_cubeIDE: C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE/stm32cubeide.exe

deployment:
  c_project_path: ../application_code/audio/STM32H7P
  IDE: GCC
  verbosity: 1
  hardware_setup:
    serie: STM32H7
    board: STM32H7P5I-DK
  build_conf: debug_GCC_STM32H7P5I-DK
  unknown_class_threshold: 0.5 # Threshold used for OOD detection. Mutually exclusive with use_garbage_class
                               # Set to 0 to disable. To enable, set to any float between 0 and 1.
```

**NOTE:** On the STM32H7P5I-DK, `serie` must be set to `STM32H7` (not `STM32H7P`), and `board` to `STM32H7P5I-DK`. See [Specific instructions for STM32H7P5I-DK](#27-specific-instructions-for-stm32h7p5i-dk) for the additional requirements of this board.

- `c_project_path`: *path*, path to the C application:
  - `../application_code/sensing/STM32U5` if deploying on B-U585I-IOT02A.
  - `../application_code/audio/STM32N6` if deploying on STM32N6570-DK.
  - `../application_code/audio/STM32U3` if deploying on NUCLEO-U3C5ZI-Q.
  - `../application_code/audio/STM32H7P` if deploying on STM32H7P5I-DK.
- `IDE`: toolchain to use to compile the C application. Should be `GCC`.
- `verbosity`: verbosity of the compiler.
- `hardware_setup`: series and board on which to deploy the model. Currently, only the B-U585I-IOT02A, STM32N6570-DK, NUCLEO-U3C5ZI-Q and STM32H7P5I-DK boards are supported.
- `build_conf`: build configuration of the C application:
  - B-U585I-IOT02A: `debug`.
  - STM32N6570-DK: one of `BM` (default), `FREERTOS`, `BM_LP`, `FREERTOS_LP`.
  - NUCLEO-U3C5ZI-Q: `Debug` (HSP enabled for preprocessing) or `Debug_No_HSP` (HSP disabled for preprocessing).
  - STM32H7P5I-DK: `debug_GCC_STM32H7P5I-DK` (HSP enabled for preprocessing).
- `unknown_class_threshold`: *float*, used for OOD (out-of-distribution) sample detection at runtime. If > 0, the model output probabilities are thresholded, and if the maximum probability is below this threshold, "Unknown class" is displayed instead of the model prediction.
  **WARNING: mutually exclusive with `dataset.use_garbage_class`.** See [Out-of-distribution sample detection](#3-out-of-distribution-sample-detection) for more details.

### 2.7 Specific instructions for STM32H7P5I-DK

Unlike the other boards, the [STM32H7P application](https://github.com/STMicroelectronics/STM32H7P-GettingStarted-AudioEventDetection/) is not built with STM32CubeIDE. It is configured and built with CMake and Ninja, then flashed with STM32CubeProgrammer. The model zoo generates the model with STEdgeAI Core for the Neural-ART accelerator, copies the generated files into the application, builds it, and flashes the board automatically, but the following requirements apply:

- **Local STEdgeAI Core only**: `tools.stedgeai.on_cloud` must be set to False, and `tools.stedgeai.path_to_stedgeai` must point to a local installation of [STEdgeAI Core](https://www.st.com/en/development-tools/stedgeai-core.html). The application was developed with STEdgeAI Core 4.1.0.
- **Build and flashing tools**: the following tools must be available, otherwise deployment stops with an error listing the missing tools:
  - `cmake` and `ninja` must be in your `PATH`. They are, for example, installed with [STM32CubeIDE for Visual Studio Code](https://marketplace.visualstudio.com/items?itemName=stmicroelectronics.stm32-vscode-extension).
  - the ARM GCC toolchain (`arm-none-eabi-gcc`) and STM32CubeProgrammer (`STM32_Programmer_CLI`). Like for the other boards, they are looked up in the environment variables, then in your `PATH`, then in the STM32CubeIDE installation set in `tools.path_to_cubeIDE`. STM32CubeIDE 2.2.0 or later is required.
- **Sampling rate**: `preprocessing.target_rate` must be set to `16000`.
- **Hardware setup**: `deployment.hardware_setup.serie` must be set to `STM32H7` and `deployment.hardware_setup.board` to `STM32H7P5I-DK`.
- **Build configuration**: `deployment.build_conf` must be set to `debug_GCC_STM32H7P5I-DK`, the only CMake preset available in the application. The HSP is always used to accelerate the preprocessing.

### 2.8 Hydra and MLflow settings

The model zoo uses MLflow to record logs when running. Configure the `mlflow` and `hydra` sections of your configuration file as in the example below:

```yaml
mlflow:
  uri: ./experiments_outputs/mlruns

hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

You can then access the logs by going to `./experiments_outputs` in your favorite shell, using the command `mlflow ui`, and opening the provided IP address in your browser.

## 3. Out-of-distribution sample detection

A common issue in audio event detection applications is being able to reject samples which do not come from one of the classes the model is trained on. The model zoo provides several baseline options for doing this.

The first option consists of thresholding the network output probabilities at runtime. **This is a naive baseline which does not yield great results**, but is a good starting point.

You can set the threshold in the configuration file, by tuning the `deployment.unknown_class_threshold` parameter (see [Deployment section](#26-deployment-section)). This parameter is a float between 0 and 1. Setting it to 0 disables the thresholding, while setting it above 0 displays the sample as belonging to the "unknown" class if the maximum probability output by the network for this sample is lower than the threshold, and displays the class predicted by the network if the probability is above the threshold.

The second option consists of adding an additional "Other" class to your model at training time, using samples from the dataset which do not belong to any of the classes specified in `dataset.class_names`. The pretrained `yamnet_e256_unknownclass` model of the ST Edge AI Model Explorer follows this approach (see the [models guide](models.md#21-yamnet)).

**IMPORTANT NOTE**: this feature is **experimental**. It yields **very poor results** if the dataset provided does not have a very large number of unused classes to lump into the "Other" class. Do not expect great results from this, unless you are using a dataset with a LOT of different classes, and you are using a small subset of them (for example, using 5 classes out of 200 with FSD50K).

To enable this option, set the `dataset.use_garbage_class` parameter to True (see the [datasets guide](datasets.md#4-dataset-section)). Additionally, you can use the `dataset.n_samples_per_garbage_class` parameter to control how many samples from each unused class are sent to the "Other" class. This can help keep the resulting dataset balanced.

**IMPORTANT NOTE: to use this feature in deployment, it must have been enabled when training your model.**

**IMPORTANT NOTE: these two methods are NOT COMPATIBLE, and cannot be used together.** You must enable one or the other, or none at all. This means that if `dataset.use_garbage_class` is set to True, then `deployment.unknown_class_threshold` must be set to 0, and if `deployment.unknown_class_threshold` is set to a float > 0, then `dataset.use_garbage_class` must be set to False.

## 4. Running deployment

### 4.1 Attach the board

To build the project and flash the target board, connect the board to your computer. For example, connect a B-U585I-IOT02A using the micro-USB port on the board.

### 4.2 Run stm32ai_main.py

Once your configuration file is properly configured, and `operation_mode` is set to `deployment`, run the following command from the `audio_event_detection` folder:

```bash
python stm32ai_main.py
```

If you chose to update one of the example configuration files, run, for example:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name deployment_n6_config.yaml
```

This generates the C code, copies the model files into the C application project, builds the C project, and flashes the board.

If using the STM32N6570-DK, toggle the boot switches to the left and power cycle the board once the deployment is complete.

If using the STM32H7P5I-DK, the board is reset automatically after flashing, and the application starts running.

### 4.3 Quantize and deploy with chain_qd

The `chain_qd` operation mode quantizes a float model, then deploys the quantized model. It requires a `quantization` section in addition to the sections described above (see the [quantization guide](quantization.md)). An example is available in [chain_qd_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/config_file_examples/chain_qd_config.yaml):

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_qd_config.yaml
```

## 5. Results on the board

Once flashed, the board can be connected through a serial terminal, and the output of the inference can be seen in the serial terminal. To connect the serial port, follow the steps shown in the figure below:

![Tera Term serial connection](../img/aed_tera_term_connection.png)

**The baud rate depends on the C application:**

- **If deploying on STM32U5, STM32U3 or STM32H7P using the applications located in `application_code/sensing/STM32U5/`, `application_code/audio/STM32U3/` or `application_code/audio/STM32H7P/`, the expected baud rate is 115200.**
- **If deploying on STM32N6 using the application located in `application_code/audio/STM32N6/`, the expected baud rate is 14400.**

After a successful connection, perform a reset using the [RESET] button on the board. This resets the board and starts running the inference of the AI model on the board using real-time data from the digital microphone. The following figure shows a screenshot of the [STM32U5 application](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/application_code/sensing/STM32U5/README.md) running the inference on the board:

![AED application running on the board](../img/aed_getting_started_running.png)

The output display may look slightly different depending on the C application used.

**If nothing is displayed on the serial output after flashing and resetting the board, make sure you set the correct baud rate in your serial connection as described above.**

Each line in the Tera Term terminal shows the output of one inference from the live data. Inference is run once each second. The `signal` label shows the signal index or number, `class` shows the label of the detected class, and `dist` shows the probability distribution of the confidence of the signal to belong to any given class, with classes sorted in alphabetical order.

On the STM32H7P5I-DK, the output is different. Audio is acquired in windows of 960 ms, and inference only runs when the input signal is loud enough to exceed the application's silence threshold. The console periodically displays the CPU load of the preprocessing and of the inference, and prints a line such as `"dog" (93 %) detected after 37 s` each time a class is detected. Sending any character in the serial terminal stops the processing and displays a summary of the preprocessing and inference timings. Press the [RESET] button to restart the application. See the [STM32H7P application overview](https://github.com/STMicroelectronics/STM32H7P-GettingStarted-AudioEventDetection/blob/main/doc/Application-Overview.md) for an example of the output.

## 6. Restrictions

- In this version, application code for deployment is only supported on the [B-U585I-IOT02A](https://www.st.com/en/evaluation-tools/b-u585i-iot02a.html), [STM32N6570-DK](https://www.st.com/en/evaluation-tools/stm32n6570-dk.html), [NUCLEO-U3C5ZI-Q](https://www.st.com/en/evaluation-tools/nucleo-u3c5zi-q.html) and STM32H7P5I-DK boards.
- Only models quantized with an *int8* input and a *float* output are supported.
- On the STM32H7P5I-DK, only local deployment (`on_cloud: False`) with a 16 kHz sampling rate is supported.
