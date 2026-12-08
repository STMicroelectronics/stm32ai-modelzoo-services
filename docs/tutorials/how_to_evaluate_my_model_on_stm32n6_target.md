# How to evaluate a model on an STM32N6 target

> **Supported use cases:** Audio Event Detection, Face Detection, Image Classification, Object Detection, Pose Estimation, Re-Identification, Semantic Segmentation.
>
> **Dedicated guides:** Time Series Regression has its own [STM32N6 evaluation guide](how_to_evaluate_tsr_model_on_stm32n6_target.md), and ARC Fault Detection is evaluated on STM32H7P, see its [STM32H7P evaluation guide](how_to_evaluate_afd_model_on_stm32h7p_target.md).
>
> **Not supported:** Depth Estimation, Hand Posture, Human Activity Recognition, Instance Segmentation, Neural Style Transfer, Speech Enhancement.

The evaluation of a model consists in running several inferences on a representative test set in order to get a quality metric of the model, like the accuracy, the mAP, the OKS, or any other metric depending on the use case. This evaluation can be done on:
   - `host` using TensorFlow or ONNX Run Times, executed on the host machine.
   - `stedgeai_host` using a DLL containing emulated STM32 kernels implementation, executed on the host machine.
   - `stedgeai_n6` using a generic test application, executed on the STM32N6 target.


## Environment setup

The evaluation on the target requires installation and configuration of STEdgeAI Core:
- [STEdgeAI Core](https://www.st.com/en/development-tools/stedgeai-core.html)
- [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html)

A few configurations are required. Below is an example following a standard installation of STEdgeAI Core v`<x.y>`.

- The `C:/ST/STEdgeAI_Core/<x.y>/scripts/N6_scripts/config_n6.json` file should be updated to configure the N6 loader.
```json
{
        // The 2 lines below are _only used if you call n6_loader.py ALONE (memdump is optional and will be the parent dir of network.c by default)
        "network.c": "C:/ST/STEdgeAI_Core/<x.y>/script/N6_scripts/st_ai_output/network.c",
        //"memdump_path": "C:/Users/foobar/CODE/stm.ai/stm32ai_output",
        // Location of the "validation" project + build config name to be built (if applicable)
        // If using the provided project, valid build_conf names are "N6-DK" (CR5 boards), "N6-DK-legacy" (older-than-CR5-boards); "N6-Nucleo" can also be used for IAR project.
        "project_path": "C:/ST/STEdgeAI_Core/<x.y>/Projects/STM32N6570-DK/Applications/NPU_Validation",
        "project_build_conf": "N6-DK",
        // Skip programming weights to earn time (but lose accuracy) -- useful for performance tests
        "skip_external_flash_programming": false,
        "skip_ram_data_programming": false
}
```
- The `C:/ST/STEdgeAI_Core/<x.y>/scripts/N6_scripts/config.json` file should be updated to indicate the paths to the external tools.
```json
{
        // Set Compiler_type to either gcc or iar
        "compiler_type": "iar",
        // Set Compiler_binary_path to your bin/ directory where IAR or GCC can be found
        //     If "Compiler_type" == gcc, then gdb_server_path shall point to where ST-LINK_gdbserver.exe can be found
        "gdb_server_path": "C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE/plugins/com.st.stm32cube.ide.mcu.externaltools.stlink-gdb-server.win32_2.2.0.202409170845/tools/bin/",
        "gcc_binary_path": "C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE/plugins/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.12.3.rel1.win32_1.1.0.202410251130/tools/bin/",
        "iar_binary_path": "C:/Program Files/IAR Systems/Embedded Workbench 9.1/common/bin/",
        // Full path to arm-none-eabi-objcopy.exe
        "objcopy_binary_path": "C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE/plugins/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.12.3.rel1.win32_1.1.0.202410251130/tools/bin/arm-none-eabi-objcopy.exe",
        // Cube Programmer binary path
        "cubeProgrammerCLI_binary_path": "C:/Program Files/STMicroelectronics/STM32Cube/STM32CubeProgrammer/bin/STM32_Programmer_CLI.exe",
        "cubeide_path": "C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE"
}
```
Please refer to the [STEdgeAI Core getting started guide](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-neural-art-getting-started.html#ref-tools-config-n6l-json) for more information on the setup.


## Before launching the script

Each use case provides a ready-to-adapt configuration file in its `config_file_examples/` folder named `evaluation_n6_config.yaml`. This file follows the standard evaluation configuration, with a few extra N6-specific parameters.

Below are the main parameters to set.

**`general` / `model` section:**
* `model_path`: path to the model you want to evaluate.
* `operation_mode` must be set to `evaluation`.

**`evaluation` section:**
* `profile`: relates to the `user_neuralart.json` file that defines memory mapping and compiler options. `default` is a good default. See the [built-in Neural-ART compiler profiles](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-neural-art-compiler.html#ref-built-in-tool-profiles) for details.
* `input_type`: the input data type entering the model (`uint8`, `int8`, or `float32`). Camera pipelines typically output `uint8`; audio pipelines may use `int8` or `float32`.
* `output_type`: the output data type expected by the post-processing step.
* `input_chpos`: input data layout — `chlast` (NHWC) for standard camera `.tflite`/`.onnx` models; `chfirst` (NCHW) for models that expect channel-first input.
* `output_chpos`: output data layout, typically `chlast`.
* `target`: evaluation target — `host`, `stedgeai_host`, or `stedgeai_n6`. If not set, defaults to `host`.

**`dataset` section:**
* Set `test_path` (and `dataset_name` if applicable) to the dataset folder used for evaluation.

> **Note for re-identification:** this use case requires two separate evaluation datasets. Use `test_query_path` and `test_gallery_path` instead of `test_path`. An additional `reid_distance_metric` parameter (`cosine` or `euclidean`) must be set in the `evaluation` section.

**`preprocessing` section:**
* Must match the preprocessing configuration used during training.

Please refer to the online documentation on [I/O data type or layout changes](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-io-data-type-layout.html) for more information.

**`tools` section:**
* `path_to_stedgeai`: path to the STEdgeAI Core executable.

Example configuration (image classification):
```yaml
model:
   model_path: ../../stm32ai-modelzoo/image_classification/mobilenetv2/ST_pretrainedmodel_public_dataset/food101/mobilenetv2_a035_224_fft/mobilenetv2_a035_224_fft_int8.tflite

operation_mode: evaluation

evaluation:
   profile: default
   input_type: uint8     # int8 / uint8 / float32
   output_type: int8     # int8 / uint8 / float32
   input_chpos: chlast   # chlast / chfirst
   output_chpos: chlast  # chlast / chfirst
   target: stedgeai_n6   # host, stedgeai_host, stedgeai_n6

dataset:
   dataset_name: food101
   test_path: ./datasets/food101_nano

preprocessing:
   rescaling:
      scale: 1/127.5
      offset: -1
   resizing:
      interpolation: bilinear
      aspect_ratio: fit
   color_mode: rgb

tools:
   stedgeai:
      path_to_stedgeai: C:/ST/STEdgeAI_Core/<x.y>/Utilities/windows/stedgeai.exe

mlflow:
   uri: ./experiments_outputs/mlruns

hydra:
   run:
      dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```


## Run the script

Edit the `evaluation_n6_config.yaml` as explained above, then open a terminal (make sure to be in the use-case folder containing `stm32ai_main.py`), and run:

```powershell
python stm32ai_main.py --config-path ./config_file_examples --config-name evaluation_n6_config.yaml
```

You can also use any `.yaml` file:
```powershell
python stm32ai_main.py --config-path=path_to_the_folder_of_the_yaml --config-name=name_of_your_yaml_file
```

## Script outcome

Close to the end of the log, you will see the evaluation metric (accuracy, mAP, OKS, or another metric depending on the use case) for your model on the dataset you used.

> Evaluation on target may take time due to data transfers between host and target. Using between 100 and 1000 samples is a good trade-off between statistical representativeness and evaluation time.
