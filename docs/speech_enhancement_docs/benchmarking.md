# Speech Enhancement model benchmarking

Speech Enhancement model benchmarking supports ONNX models. The shared guide explains the workflow, tool selection, configuration, run commands, and results: [STM32 model benchmarking](../common/benchmarking.md).

The following points are specific to speech enhancement:

- PyTorch models cannot be benchmarked directly. They must be exported to ONNX first. The training service outputs ONNX model files.
- STEdgeAI does not handle models with a dynamic input shape. Benchmark the quantized model with a static input shape, `quantized_model_int8_static.onnx`, produced by the [quantization service](quantization.md).
- For speech enhancement, the only board available for deployment is the STM32N6570-DK. Therefore, we recommend setting `board` to `STM32N6570-DK`.

You can benchmark your own model by setting `model_path`:

```yaml
operation_mode: benchmarking

model:
  model_path: path/to/your/quantized_model_int8_static.onnx

benchmarking:
  board: STM32N6570-DK
```

Alternatively, leave `model_path` empty to benchmark a pretrained model from the ST Edge AI Model Explorer, as in the ready-to-use example below. See the [models guide](models.md) for the list of available pretrained models.

- [Benchmarking configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/benchmarking_config.yaml)

To quantize a float model and benchmark the quantized model in a single run, use the `chain_qb` operation mode, described in the [quantization guide](quantization.md). The `chain_tqeb` and `chain_eqeb` chains also end with a benchmark of the quantized model.

Update the configuration for your model and target, then follow the [common guide](../common/benchmarking.md) to run benchmarking.
