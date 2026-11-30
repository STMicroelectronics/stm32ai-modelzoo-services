# Time Series Classification models

The use case provides tsai-based time-series classifiers, including convolutional networks, recurrent models, transformers, and model-zoo variants. The full model registry and architecture defaults are maintained in [`models.py`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/tsai_adapter/src/models/models.py).

Examples of registered names include:

- Convolutional: `fcn`, `fcnplus`, `rescnn`, `resnet`, `inceptiontime`, `inceptiontimeplus`, `tcn`, `xcm`
- Recurrent and attention-based: `lstm_fcn`, `tst`, `gmlp`
- Model-zoo variants: `fcnplusres`, `fcnplusres64`, `inceptiontime16`
- Custom example: `simplecnn1d`

For training, `model.model_name` selects a registered architecture. Optional `model.arch_params` overrides its default constructor parameters. Model names are case-insensitive.

## Pretrained models

Pretrained models are loaded by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models). Select one with `model.model_name`, `model.pretrained_dataset_name`, `model.input_shape`, and `model.model_precision`:

| `pretrained_dataset_name` | `input_shape` | Example `model_name` values |
|:--|:--|:--|
| `custom_home_devices` | `[1, 1, 720]` | `fcn`, `fcnplus`, `fcnplusres`, `fcnplusres64`, `inceptiontime`, `inceptiontime16`, `rescnn`, `resnet`, `xresnet1d18` |
| `natops` | `[1, 24, 51]` | `inceptiontimeplus17x17`, `lstm_fcn`, `rescnn`, `resnet`, `simplecnn1d`, `xcm` |

Most models are available with `model_precision` set to `float32`, `w8a8_ptq`, or `w8a16_ptq_qmn`. The full list is maintained in the [pretrained model registry](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/tsai_adapter/wrappers/models/models_urls.py).

```yaml
model:
  model_name: inceptiontime16
  input_shape: [1, 1, 720]
  pretrained_dataset_name: custom_home_devices
  model_precision: w8a16_ptq_qmn
```

## Model files

Training saves a tsai learner (`.pkl`) and exports an ONNX model (`.onnx`). Use `.pkl` to resume training; use ONNX artifacts for evaluation, quantization, prediction, or benchmarking.

The model input shape is `[batch, channels, sequence_length]`. The embedded batch size is `1`; for example, `[1, 24, 51]` represents a multivariate sample with 24 channels and 51 time steps.

See [Training](training.md) for selection and configuration examples.
