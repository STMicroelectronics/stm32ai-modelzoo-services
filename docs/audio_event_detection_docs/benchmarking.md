# Audio Event Detection model benchmarking

Audio event detection (AED) model benchmarking supports Keras (`.h5` or `.keras`), TFLite (`.tflite`) and ONNX (`.onnx`) models. The shared guide explains the workflow, tool selection, configuration, run commands, and results: [STM32 model benchmarking](../common/benchmarking.md).

## 1. AED-specific settings

The model to benchmark is set with `model_path`, or selected by name as described in the [models guide](models.md#26-using-a-pretrained-checkpoint-by-name). The `dataset`, `preprocessing` and `feature_extraction` sections are not needed for the `benchmarking` operation mode.

The `tools` section configures STEdgeAI Core, which benchmarks models and converts them to C code:

```yaml
tools:
  stedgeai:
    optimization: balanced
    on_cloud: True
    path_to_stedgeai: C:/ST/STEdgeAI/<x.y>/Utilities/windows/stedgeai.exe
  path_to_cubeIDE: C:/ST/STM32CubeIDE_<*.*.*>/STM32CubeIDE/stm32cubeide.exe

benchmarking:
   board: B-U585I-IOT02A     # Name of the STM32 board to benchmark the model on
```

For AED, the only boards available for deployment are the B-U585I-IOT02A, STM32N6570-DK, NUCLEO-U3C5ZI-Q and STM32H7P5I-DK, so we recommend setting `board` to 'B-U585I-IOT02A', 'STM32N6570-DK', 'NUCLEO-U3C5ZI-Q' or 'STM32H7P5I-DK'.

## 2. Configuration examples

Ready-to-use YAML examples are available in the Audio Event Detection configuration folder:

- [Benchmarking configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/config_file_examples/benchmarking_config.yaml)
- [Quantization followed by benchmarking (`chain_qb`)](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/config_file_examples/chain_qb_config.yaml)

Update the configuration for your model and target, then follow the common guide to run benchmarking. For a quick walkthrough, see the [quick benchmarking tutorial](../tutorials/how_to_quickly_benchmark_a_model.md).
