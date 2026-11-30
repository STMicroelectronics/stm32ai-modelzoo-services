# Time Series Regression (TSR) STM32 model quantization

This guide explains how to quantize a TSR ONNX model for STM32 deployment. Quantization reduces Flash and RAM usage and accelerates inference by representing weights and activations in lower precision (e.g. from float32 to int8 or int16). The TSR module supports post-training quantization (PTQ) via two backends:

- **ONNX Runtime quantizer** — default, uses `onnxruntime.quantization`.
- **AMD-quark quantizer** — automatically selected when `AdaQuant: True` or `Qmn: True`. 

Please note that Tflite quantizer is not available for TSR.

For the shared quantization workflow follow the [STM32 model quantization guide](../common/quantization.md).
For advanced ONNX modes—including tensor inspection, mixed-precision quantization, calibration dataset search, and Qmn/AdaQuant—see the [advanced ONNX quantization guide](../common/advanced_quantization.md).

Time Series Regression YAML examples are available in the public repository:

- **Standard quantization:** [standard quantization](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/tsai_adapter/config_file_examples/quantization_config.yaml)
- **Chained services including quantization:** [chain_eqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/tsai_adapter/config_file_examples/chain_eqe_config.yaml), [chain_eqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/tsai_adapter/config_file_examples/chain_eqeb_config.yaml), [chain_qb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/tsai_adapter/config_file_examples/chain_qb_config.yaml), [chain_qd](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/tsai_adapter/config_file_examples/chain_qd_config.yaml), [chain_tqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/tsai_adapter/config_file_examples/chain_tqe_config.yaml) and [chain_tqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/tsai_adapter/config_file_examples/chain_tqeb_config.yaml).
- **User configuration:** [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/user_config.yaml)

## 1. Configuration

Start from the config used during training to guarantee consistent preprocessing and input shape. Each training run stores its resolved config under `experiments_outputs/<timestamp>/.hydra/`.

To quantize:
1. Copy or recreate the training config in `user_config.yaml`.
2. Set `operation_mode: quantization`.
3. Use `model_name` + `pretrained_dataset_name` + `input_shape` (+ `model_precision`) to load a pretrained model by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models), or `model_path: <path-to-your-model>` pointing to an ONNX file (`input_shape` is then auto-detected and does not need to be set). The two are mutually exclusive. `model_precision` is optional and defaults to `float32`.
4. Specify quantization parameters.

A quantization section is of course required in all the operation modes that include a quantization. You still need a `dataset`, `model`, and `preprocessing` section. Please refer to the TSR example YAML provided in previous section.

## 2. Quantization parameters

ONNX quantizer parameters follow the [STM32 model quantization guide](../common/quantization.md).
For advanced ONNX modes—including tensor inspection, mixed-precision quantization, calibration dataset search, and Qmn/AdaQuant—please refer to the [advanced ONNX quantization guide](../common/advanced_quantization.md).

## 3. Results and artifacts

After quantization, the output directory contains:

```
experiments_outputs/<timestamp>/
├── quantized_models/
│   └── <model_name>_<dataset_name>_<input_shape>_<precision>.onnx   ← quantized model
│       e.g. fcnplus_electric_motor_temperature_1x50x32_w8a16_ptq_qmn.onnx
├── auxiliary_models/            ← intermediate ONNX files (shape-inferred, opset-updated)
└── stm32ai_main.log
```

The output filename follows the naming convention produced by `get_full_model_path`:
- `<precision>` = `w8a8_ptq`, `w8a16_ptq`, `w8a16_ptq_qmn`, etc. (derived from `quantization` settings)
- The same file is used automatically by subsequent services in chained modes (e.g. `chain_eqeb`).

## 5. Accuracy comparison

To compare float vs quantized model accuracy, use a chained mode that evaluates both:

```yaml
operation_mode: chain_eqe    # Evaluate → Quantize → Evaluate
```

Or run evaluation separately on each model:

```bash
# Float model (from the ST Edge AI Model Explorer)
python stm32ai_main.py operation_mode=evaluation model.model_name=fcnplus model.pretrained_dataset_name=electric_motor_temperature model.model_precision=float32 "model.input_shape=[1,50,32]"

# Quantized model (produced by quantization run)
python stm32ai_main.py operation_mode=evaluation model.model_path=./experiments_outputs/<timestamp>/quantized_models/fcnplus_electric_motor_temperature_1x50x32_w8a16_ptq_qmn.onnx "model.input_shape=[1,50,32]"
```

View and compare results in MLflow:

```bash
cd experiments_outputs
mlflow ui
```
