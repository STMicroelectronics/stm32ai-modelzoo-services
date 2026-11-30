# How to evaluate my model on STM32H7P target?

The evaluation of a model consists in running several inferences on a representative test set in order to get a quality metric of the model, like the accuracy, or any other metric depending on the UC. This evaluation can be done on :
   - "host" using TensorFlow Lite or ONNX Run Times and executed on the host machine.
   - "stedgeai_host" using a DLL containing emulated STM32 kernels implementation and executed on the host machine
   - "stedgeai_h7p" using a generic test application and executed on the STM32H7P target (STM32H7P5I-Nucleo board)


## Environment setup:
The evaluation on the target requires installation and configuration of ST Edge AI Core you can find here :
- [STEdgeAI Core](https://www.st.com/en/development-tools/stedgeai-core.html)
- [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html)

A few configurations are required, please find below an example following a standard installation of STEdgeAI Core v4.1 (validated with STM32CubeIDE 2.2.0 and STM32CubeProgrammer 2.23.0, which is included in STM32CubeIDE 2.2.0).
The loader accepts JSON with full-line `//` comments; replace the example paths and placeholders with values for your installation.

- The 'C:/ST/STEdgeAI/4.1/Utilities/scripts/N6_scripts/config_h7p.json' file should be updated to configure the H7P loader.
```json5
{
	// The 2 lines below are _only used if you call h7p_loader.py ALONE (memdump is optional and will be the parent dir of network.c by default)
	"network.c": "C:/ST/STEdgeAI/4.1/Utilities/scripts/N6_scripts/st_ai_output/network.c",
	//"memdump_path": "C:/Users/foobar/CODE/stm.ai/stm32ai_output",
	// Location of the "validation" project  + build config name to be built (if applicable)
	// If using the provided project, the valid build_conf name is "H7P-Nucleo".
	"project_path": "C:/ST/STEdgeAI/4.1/Projects/STM32H7P5I-Nucleo/Applications/NPU_Validation",
	"project_build_conf": "H7P-Nucleo",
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
Please refer to [stedge ai core getting started](https://stedgeai-dc.st.com/assets/embedded-docs/stneuralart_getting_started.html) for more information on how it works and on the setup.


## Before launching the stm32ai_main.py script:
The script uses a configuration file. Adapt the [evaluation_h7p_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/evaluation_h7p_config.yaml) example.
It is using a standard configuration file used for evaluation, with a few more parameters to define.
Below are the main parameters to set.
* The `model` section can be defined either with `model_name` + `pretrained_dataset_name` + `input_shape` + `model_precision` to load a matching pretrained model by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models), or with `model_path: <path-to-your-model>` set to the path of the quantized (`.tflite` or `.onnx`) model you want to evaluate. Use only one of the two.
* The `operation_mode` must be set to `evaluation`

In the evaluation section:
* `profile` : This relates to the `neural_art.json` file shipped with STEdgeAI Core that contains various profiles the memory mapping and the compiler options. This is for advanced users and `default` is very good to start with. More information in [this article](https://stedgeai-dc.st.com/assets/embedded-docs/stneuralart_neural_art_compiler.html#ref_built_in_tool_profiles).
* `input_type` : This is the quantized input type of the Arc Fault Detection signal (4 channels x 512 samples). This is typically `int8` or `uint8`.
* `output_type` : This is the output type expected after model execution (the 2-class normal/arc logits). This can be set to `int8` here.
* `input_chpos` : This refers to the input data layout (channel last vs channel first) of the `(4, 512, 1)` tensor. As the AFD models are trained with a channel-last layout, this should be set to `chlast`.
* `output_chpos` : This refers to the output data layout. 
* `target` : This must be set to `stedgeai_h7p` to run the evaluation on the STM32H7P target (or `stedgeai_host` to run the same generated model emulated on the host, or `host` for a plain TFLite/ONNX host evaluation).
* `batch_size` : (optional, default `10`) Number of self-generated random samples used by `stedgeai validate` to compare the generated model against the reference model (cross-accuracy report).
If none of those parameters are set, the default evaluation is on host and other evaluation parameters are useless.

In the dataset section:
* Set the `dataset_name` and `test_path` to the dataset used for the evaluation (a CSV file, same as for the host evaluation)
* `training_path` must also be set to the training dataset (CSV file) whenever `preprocessing.normalization` is enabled, since the training data statistics are needed to reproduce the same preprocessing used at training time. It is not required otherwise.

The `preprocessing` section must be set as usual to align the preprocessing (downsampling, normalization, time/frequency domain) with the same configuration used during the model training.

In the Tools section:
* `path_to_stedgeai` : This the path of the stedgeai core executable

```yaml
model:
   model_name: st_conv_time
   pretrained_dataset_name: afd_test_bench
   input_shape: (4, 512, 1)
   model_precision: w8a8_ptq

operation_mode: evaluation

evaluation:
   profile: default
   input_type: int8      # int8 / uint8 / float32
   output_type: int8     # int8 / uint8 / float32
   input_chpos: chlast   # chlast / chfirst
   output_chpos: chlast  # chlast / chfirst
   target: stedgeai_h7p # host, stedgeai_host, stedgeai_h7p

dataset:
   dataset_name: afd_test_bench
   class_names: [normal, arc]
   training_path: ./datasets/afd_test_bench/Arc_and_Normal_train.csv
   test_path: ./datasets/afd_test_bench/Arc_and_Normal_test.csv

preprocessing:
   downsampling: True
   normalization: True
   time_domain: True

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
Edit the evaluation_h7p_config.yaml as explained above then open a CMD (make sure to be in the arc_fault_detection folder containing the stm32ai_main.py script), and run the command:

```powershell
python stm32ai_main.py --config-path ./config_file_examples --config-name evaluation_h7p_config.yaml
```
You can also use any .yaml file using command below:
```powershell
python stm32ai_main.py --config-path=path_to_the_folder_of_the_yaml --config-name=name_of_your_yaml_file
```

## Script outcome:
Close to the end of the log, you will see the accuracy of your model on the dataset you used.
Please remember that evaluation on target may take time mainly because of data transfers between the host and the target, so an appropriate number of samples should be used for this task. Not less than 100 for a representative statistics and no more than 1000 for a reasonable evaluation time sounds a good tradeoff.

The same `target` parameter (`host`, `stedgeai_host`, `stedgeai_h7p`) is also available in the `prediction` section of [prediction_h7p_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/prediction_h7p_config.yaml) to run prediction on the STM32H7P target.
