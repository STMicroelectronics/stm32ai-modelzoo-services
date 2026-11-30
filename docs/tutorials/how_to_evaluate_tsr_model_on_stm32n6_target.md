# How to evaluate my model on STM32N6 target?

The evaluation of a model consists in running several inferences on a representative test set in order to get a quality metric of the model, like the MAE, the RMSE, the R² or any other regression metric. This evaluation can be done on :
   - "host" using the ONNX Runtime and executed on the host machine.
   - "stedgeai_host" using a DLL containing emulated STM32 kernels implementation and executed on the host machine
   - "stedgeai_n6" using a generic test application and executed on the STM32N6 target

On-target/emulated evaluation and prediction use an **ONNX model**, commonly the quantized artifact
produced by the `quantization` operation mode. Model and operator support depend on the target and
STEdgeAI version. The native tsai `Learner` (`.pkl`) can only be evaluated or used for prediction on the host.


## Environment setup:
The evaluation on the target requires installation and configuration of ST Edge AI Core you can find here :
- [STEdgeAI Core](https://www.st.com/en/development-tools/stedgeai-core.html)
- [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html)

A few configurations are required, please find below an example following a standard installation of STEdgeAI Core v4.1 (validated with STM32CubeIDE 2.2.0 and STM32CubeProgrammer 2.23.0, which is included in STM32CubeIDE 2.2.0).
The loader accepts JSON with full-line `//` comments; replace the example paths and placeholders with values for your installation.

- The 'C:/ST/STEdgeAI/4.1/Utilities/scripts/N6_scripts/config_n6l.json' file should be updated to configure the N6 loader.
```json5
{
	// The 2 lines below are _only used if you call n6_loader.py ALONE (memdump is optional and will be the parent dir of network.c by default)
	"network.c": "C:/ST/STEdgeAI/4.1/Utilities/scripts/N6_scripts/st_ai_output/network.c",
	//"memdump_path": "C:/Users/foobar/CODE/stm.ai/stm32ai_output",
	// Location of the "validation" project  + build config name to be built (if applicable)
	// If using the provided project, valid build_conf names are "N6-DK" (CR5 boards), "N6-DK-legacy" (older-than-CR5-boards); "N6-Nucleo" can also be used for IAR project.
	"project_path": "C:/ST/STEdgeAI/4.1/Projects/STM32N6570-DK/Applications/NPU_Validation",
	"project_build_conf": "N6-DK",
	// Skip programming weights to earn time (but lose accuracy) -- useful for performance tests
	"skip_external_flash_programming": false,
	"skip_ram_data_programming": false
}
```
- The 'C:/ST/STEdgeAI/4.1/Utilities/scripts/N6_scripts/config.json' file should be updated to indicate the paths to find the external tools.
```json5
{
	// Set Compiler_type to either gcc or iar
	"compiler_type": "gcc",
	// Set Compiler_binary_path to your bin/ directory where IAR or GCC can be found
	//     If "Compiler_type" == gcc, then gdb_server_path shall point to where ST-LINK_gdbserver.exe can be found
	"gdb_server_path": "C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE/plugins/com.st.stm32cube.ide.mcu.externaltools.stlink-gdb-server.win32_2.2.500.202604010938/tools/bin",
   "make_binary_path": "C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE/plugins/com.st.stm32cube.ide.mcu.externaltools.make.win32_2.2.200.202604021615/tools/bin/make.exe",
	"gcc_binary_path": "C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE/plugins/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.win32_1.0.100.202602081740/tools/bin/",
	"iar_binary_path": "C:/Program Files/IAR Systems/Embedded Workbench 9.1/common/bin/",
	// Cube Programmer binary path
	"cubeProgrammerCLI_binary_path": "C:/Program Files/STMicroelectronics/STM32Cube/STM32CubeProgrammer/bin/STM32_Programmer_CLI.exe",
	"cubeide_path":"C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE"
}
```
Please refer to [stedge ai core getting started on how to evaluate a model on STM32N6 board](https://stedgeai-dc.st.com/assets/embedded-docs/stneuralart_getting_started.html#ref_tools_config_n6l_json) for more information on how it works and on the setup.


## Before launching the stm32ai_main.py script:
The script uses a configuration file. Adapt the [evaluation_n6_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/config_file_examples/evaluation_n6_config.yaml) example.
It is using a standard configuration file used for evaluation, with a few more parameters to define.
Below are the main parameters to set.
* The `model` section can use `model_name` + `pretrained_dataset_name` + `input_shape` + `model_precision` to load a matching pretrained model by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models) (as shown below), or `model_path: <path-to-your-model>` for a local **ONNX** model, typically the quantized output from `quantization`. Use only one of the two. Choose input and output types supported by the model and target. TFLite and `.pkl` models are not supported by this TSR target workflow.
* The `operation_mode` must be set to `evaluation`

In the evaluation section:
* `profile` : This relates to the `neural_art.json` file shipped with STEdgeAI Core that contains various profiles the memory mapping and the compiler options. This is for advanced users and `default` is very good to start with. More information in [this article](https://stedgeai-dc.st.com/assets/embedded-docs/stneuralart_neural_art_compiler.html#ref_built_in_tool_profiles).
* `input_type` : This is the quantized input type of the time series window fed to the model. This is typically `int8`.
* `output_type` : This is the output type expected after model execution (the regression outputs). 
* `input_chpos` : This refers to the input data layout (channel last vs channel first) of the model's input tensor. tsai/ONNX-exported TSR models typically expect `chfirst`; if you see an `invalid shape` error from the AI runner at evaluation/prediction time, try switching this value.
* `output_chpos` : This refers to the output data layout, generally `chfirst` for the same reason.
* `target` : This is to set the type of evaluation (host, stedgeai_host, stedgeai_n6)
* `batch_size` : (optional, default `10`) Number of self-generated random samples used by `stedgeai validate` to compare the generated model against the reference ONNX model (cross-accuracy report).
If none of those parameters are set, the default evaluation is on host and other evaluation parameters are useless.

In the dataset section:
* Set the `dataset_name` and `test_path` to the dataset (`.npz` file) used for the evaluation.
* `training_path` must also be set to the training dataset (`.npz` file) whenever `preprocessing.standardization` is enabled, since the training data statistics (mean/std) are needed to reproduce the same preprocessing used at training/quantization time. It is not required otherwise.

The `preprocessing` section must be set as usual to align the preprocessing (FFT, standardization) with the same configuration used during the model training/quantization.

In the Tools section:
* `path_to_stedgeai` : This the path of the stedgeai core executable

```yaml
model:
  model_name: fcnplus
  pretrained_dataset_name: electric_motor_temperature
  input_shape: [1, 50, 32]
  model_precision: w8a8_ptq

operation_mode: evaluation

evaluation:
   profile: default
   input_type: int8       # int8 / uint8 / float32 (int16 falls back to no dtype flag, uses model's native type)
   output_type: float32   # int8 / uint8 / float32 (int16 falls back to no dtype flag, uses model's native type)
   input_chpos: chfirst   # chlast / chfirst
   output_chpos: chfirst  # chlast / chfirst
   target: stedgeai_n6 # host, stedgeai_host, stedgeai_n6

dataset:
   dataset_name: electric_motor_temperature
   training_path: datasets/ElectricMotorTemperature/single/training_data.npz
   test_path: datasets/ElectricMotorTemperature/single/test_data.npz

preprocessing:
   apply_fft: false
   standardization: true

tools:
   stedgeai:
      path_to_stedgeai: C:/ST/STEdgeAI/4.1/Utilities/windows/stedgeai.exe

mlflow:
   uri: ./experiments_outputs/mlruns

hydra:
   run:
      dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```


## Run the script:
Edit the evaluation_n6_config.yaml as explained above then open a CMD (make sure to be in the time_series_regression folder containing the stm32ai_main.py script), and run the command:

```powershell
python stm32ai_main.py --config-path ./config_file_examples --config-name evaluation_n6_config.yaml
```
You can also use any .yaml file using command below:
```powershell
python stm32ai_main.py --config-path=path_to_the_folder_of_the_yaml --config-name=name_of_your_yaml_file
```

## Script outcome:
Close to the end of the log, you will see the MAE, RMSE, and R² of your model on the dataset you used, overall and per-target for multi-target regression.
Please remember that evaluation on target may take time mainly because of data transfers between the host and the target, so an appropriate number of samples should be used for this task. Not less than 100 for a representative statistics and no more than 1000 for a reasonable evaluation time sounds a good tradeoff.

The same `target` parameter (`host`, `stedgeai_host`, `stedgeai_n6`) is also available in the `prediction` section of [prediction_n6_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/config_file_examples/prediction_n6_config.yaml) to run prediction on the STM32N6 target.
