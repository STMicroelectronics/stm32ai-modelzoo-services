# How to compare arc fault detection accuracy after quantization

Use `chain_eqe` to evaluate a float AFD model, quantize it, and evaluate the result on the same held-out split. Compare the reported accuracy and confusion matrices before using the quantized model.

## 1. Prepare the configuration

Copy [chain_eqe_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/chain_eqe_config.yaml) to `arc_fault_detection/` as `compare_afd.yaml`. Keep its general, quantization, MLflow, and Hydra sections.

Replace the `model` section with a float Keras model path, or retain the example's registered float model and matching shape:

```yaml
model:
  model_path: /path/to/float_model.keras

operation_mode: chain_eqe
```

Set `dataset.training_path` to the original training CSV when normalization is enabled, `dataset.test_path` to a held-out labeled CSV, and `dataset.quantization_path` to representative labeled calibration data. Keep `class_names` and preprocessing identical to training. Do not use the test set for calibration. See the [dataset guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/arc_fault_detection_docs/datasets.md).

The example uses `TFlite_converter` and produces a quantized TFLite model. See the [AFD quantization guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/arc_fault_detection_docs/quantization.md) for the ONNX alternative and calibration selection.

## 2. Run and compare

From `arc_fault_detection/`, run:

```bash
python stm32ai_main.py --config-path . --config-name compare_afd.yaml
```

Inspect the float and quantized accuracy and confusion matrices in `experiments_outputs/<timestamp>/` and the run's `stm32ai_main.log`. The quantized artifact is in the configured `quantized_models/` directory. If the accuracy change is unacceptable, check preprocessing and the representativeness of the calibration data.

To also benchmark the quantized model, use [chain_eqeb_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/chain_eqeb_config.yaml) and configure the target and tools.
