# Time Series Classification evaluation

Evaluate a trained or pretrained time-series classifier on labelled data. The service reports classification metrics and saves a confusion matrix. Start with [`evaluation_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/evaluation_config.yaml).

## 1. Configure evaluation

Set `operation_mode: evaluation`, select a model, and provide labelled test data. Use the same class order and preprocessing settings as training:

```yaml
operation_mode: evaluation

model:
  model_path: ./experiments_outputs/<date_time>/saved_models/<model>_<dataset>_<input_shape>_float32.onnx

dataset:
  dataset_name: custom_home_devices
  training_path: ./datasets/custom_home_devices/train.npz
  test_path: ./datasets/custom_home_devices/test.npz
  class_names: [Kettle, Toaster, Washing Machine, Tumbler, Dishwasher, Fridge/Freezer]

preprocessing:
  apply_fft: false
  standardization: true
```

You can instead use `model_name` to load a pretrained model from the model zoo; `model_name` and `model_path` cannot be used together. The input shape and precision must match the registered model. `model_path` accepts `.onnx` and `.pkl` files. For standardized custom data, provide the same `training_path` used to compute training statistics.

Evaluation uses `test_path` when provided. Otherwise, `test_split` (default `0.2`) of the training data is used as the test set.

## 2. Run evaluation

From `time_series_classification/`:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name evaluation_config.yaml
```

### Evaluate with ST Edge AI or on an STM32N6 target

Set `evaluation.target` to choose where the model runs:

- `host` (default): ONNX Runtime on the host machine.
- `stedgeai_host`: emulated STM32 kernels on the host machine, generated with ST Edge AI Core.
- `stedgeai_n6`: a generic validation application flashed on an STM32N6570-DK board.

The `stedgeai_host` and `stedgeai_n6` targets need an **ONNX** model, typically the quantized output of `quantization`; `.pkl` learners can only be evaluated on `host`. Start from [`evaluation_n6_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/config_file_examples/evaluation_n6_config.yaml) and:

- Set `tools.stedgeai.path_to_stedgeai` to your local ST Edge AI Core executable.
- Set the `evaluation` parameters `profile`, `input_type`, `output_type`, `input_chpos`, `output_chpos`, `target`, and optionally `batch_size`. Exported TSC models typically use `chfirst`.
- For `stedgeai_n6` only, install STM32CubeIDE and STM32CubeProgrammer, then update the ST Edge AI Core N6 loader files `config_n6l.json` and `config.json` with your installation paths, as described in the [environment setup](../tutorials/how_to_evaluate_tsr_model_on_stm32n6_target.md#environment-setup) of the STM32N6 evaluation tutorial.

The tutorial uses a Time Series Regression example; the setup and the `evaluation` parameters are the same for Time Series Classification.

## 3. Review results

Metrics and the confusion matrix are saved in `experiments_outputs/<date_time>/`; run details are also available in `stm32ai_main.log`. MLflow results can be viewed with `mlflow ui` from `experiments_outputs/`.
