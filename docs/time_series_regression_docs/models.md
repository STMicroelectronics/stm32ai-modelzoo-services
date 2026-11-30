# Time Series Regression models

TSR trains registered tsai/PyTorch architectures and exports them to ONNX. Model names are case-insensitive. Choose a name and optional `model.arch_params` in the [training configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/config_file_examples/training_config.yaml).

| Family | Registered `model_name` values |
|:--|:--|
| MLP | `mlp`, `gmlp` |
| Convolutional and residual | `fcn`, `fcnplus`, `fcnplusres`, `fcnplusres64`, `rescnn`, `resnet`, `resnetplus`, `omniscalecnn` |
| Inception and Xception | `inceptiontime`, `inceptiontime16`, `inceptiontimeplus`, `inceptiontimeplus17x17`, `inceptiontimeplus32x32`, `inceptiontimeplus47x47`, `inceptiontimeplus62x62`, `inceptiontimexlplus`, `multiinceptiontimeplus`, `xceptiontimeplus` |
| XResNet | `xresnet1dplus`, `xresnet1d18`, `xresnet1d34`, `xresnet1d50`, `xresnet1d101`, `xresnet1d152`, `xresnet1d18plus`, `xresnet1d34plus`, `xresnet1d50plus`, `xresnet1d101plus`, `xresnet1d152plus` |
| Recurrent | `lstm`, `gru`, `lstmplus`, `gruplus`, `lstm_fcn` |
| Other tsai architectures | `tcn`, `tst`, `xcm` |
| In-repository examples | `simplecnn1d`, `deeppmsm_cnn` |

The [native-model tutorial](../tutorials/how_to_use_native_models_tsr.md) describes architecture parameters and model selection. To add an architecture, follow the [custom-model tutorial](../tutorials/how_to_define_and_train_my_own_model_tsr.md).

## Multi-target models

For multi-target datasets, the trainer configures the model output dimension from the target array. Verify that the selected architecture trains, exports, and is supported by your intended target; registration alone does not guarantee target compatibility.

## Pretrained models and formats

Pretrained models are loaded by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models), using the model name, pretrained dataset, input shape, and precision (`model_name`, `pretrained_dataset_name`, `input_shape`, `model_precision`). Only combinations in the [checkpoint registry](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/tsai_adapter/wrappers/models/models_urls.py) are available. Use `model_path` instead only for a local or custom model; it is mutually exclusive with `model_name`.

Use an ONNX model for quantization or benchmarking. To resume training or fine-tune, use a compatible `.pkl` tsai learner produced by a training run; an ONNX export is not a trainable learner in this workflow. See [training](training.md) and [evaluation](evaluation.md) for the applicable configuration.
