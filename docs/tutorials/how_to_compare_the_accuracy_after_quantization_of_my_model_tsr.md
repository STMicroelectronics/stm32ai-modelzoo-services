# How to compare time series regression accuracy after quantization

Use `chain_eqe` to evaluate a float ONNX model, quantize it, and evaluate the quantized ONNX model on the same held-out split. Compare MAE, RMSE, and R², including per-target metrics when applicable.

## 1. Prepare the configuration

Copy [chain_eqe_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/config_file_examples/chain_eqe_config.yaml) to `time_series_regression/` as `compare_tsr.yaml`. Keep its general, quantization, MLflow, and Hydra sections.

Replace the `model` section with a float ONNX model path, or retain the example's registered float model and matching shape:

```yaml
model:
  model_path: /path/to/float_model.onnx

operation_mode: chain_eqe
```

The reference configuration expects Electric Motor Temperature NPZ files. Prepare them with the [dataset tutorial](how_to_prepare_my_own_tsr_dataset.md), or replace the dataset paths with your own. Provide representative calibration data in `quantization_path` and a separate labeled `test_path`. When standardization is enabled, provide the original `training_path` and match the training split settings and seed. Keep all other preprocessing consistent with training.

The example uses `Onnx_quantizer` with W8A16, AdaQuant, and Qmn. To use standard W8A8 quantization instead, set `weightType: Int8`, `activType: Int8`, `AdaQuant: false`, and `Qmn: false` under `quantization.onnx_quant_parameters`. See the [TSR quantization guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_regression_docs/quantization.md) for backend and calibration requirements.

## 2. Run and compare

From `time_series_regression/`, run:

```bash
python stm32ai_main.py --config-path . --config-name compare_tsr.yaml
```

Compare the float and quantized metrics in the terminal and `experiments_outputs/<timestamp>/stm32ai_main.log`. The quantized model is saved under the configured `quantized_models/` directory. If the error increases too much, verify preprocessing and calibration coverage before changing quantizer settings.

To also benchmark the quantized model, use [chain_eqeb_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/config_file_examples/chain_eqeb_config.yaml) and configure the target and tools.
