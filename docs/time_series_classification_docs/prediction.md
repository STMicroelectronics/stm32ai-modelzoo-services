# Time Series Classification prediction

Use the prediction service to classify labelled or unlabelled time-series samples. The service reports predicted classes and saves prediction artifacts. Start with [`prediction_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/prediction_config.yaml).

## 1. Configure prediction

Set `operation_mode: prediction`, a model, the input path, and class labels:

```yaml
operation_mode: prediction

model:
  model_path: ./experiments_outputs/<date_time>/quantized_models/<model>_<dataset>_<input_shape>_<precision>.onnx

dataset:
  dataset_name: custom_home_devices
  training_path: ./datasets/custom_home_devices/train.npz
  prediction_path: ./datasets/custom_home_devices/predict.npz
  class_names: [Kettle, Toaster, Washing Machine, Tumbler, Dishwasher, Fridge/Freezer]

preprocessing:
  apply_fft: false
  standardization: true
```

`prediction_path` may point to an NPZ or CSV dataset. Labels are optional for prediction; when present, the service also reports metrics. The data shape, class order, and preprocessing must match training. For standardized data, provide `training_path` so the service can compute the same statistics.

## 2. Run prediction

From `time_series_classification/`:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name prediction_config.yaml
```

### Predict with ST Edge AI or on an STM32N6 target

Set `prediction.target` to `host` (default, ONNX Runtime), `stedgeai_host` (emulated STM32 kernels on the host), or `stedgeai_n6` (STM32N6570-DK board). The `stedgeai_host` and `stedgeai_n6` targets need an **ONNX** model; `.pkl` learners can only be used on `host`. Start from [`prediction_n6_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/prediction_n6_config.yaml) and:

- Set `tools.stedgeai.path_to_stedgeai` to your local ST Edge AI Core executable.
- Set the `prediction` parameters `profile`, `input_type`, `output_type`, `input_chpos`, `output_chpos`, `target`, and optionally `batch_size`, as in the [evaluation guide](./evaluation.md#evaluate-with-st-edge-ai-or-on-an-stm32n6-target).
- For `stedgeai_n6` only, install STM32CubeIDE and STM32CubeProgrammer, then update the ST Edge AI Core N6 loader files `config_n6l.json` and `config.json` with your installation paths, as described in the [environment setup](../tutorials/how_to_evaluate_tsr_model_on_stm32n6_target.md#environment-setup) of the STM32N6 evaluation tutorial.

## 3. Review predictions

Predicted class labels and confidence values are reported in the terminal and saved to the experiment output directory. When the input data includes ground-truth labels, classification metrics and a confusion matrix are also generated.
