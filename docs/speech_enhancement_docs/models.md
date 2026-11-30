# Speech Enhancement models

Speech enhancement models are supported with PyTorch. The ST Edge AI Model Explorer includes pretrained speech enhancement models, ready for deployment on STM32N6 hardware.

## Model input and output

For this use case, we have chosen to support and provide models that operate in the frequency domain, as time-domain models do not perform well when quantized to 8-bit integer precision.

The general flow of inference is the following: a complex spectrogram of the noisy audio is computed by performing a Short-Time Fourier Transform (STFT), and the corresponding magnitude spectrogram is given as input to the model.

The model outputs a mask of the same shape as its input, and this mask is applied to the complex spectrogram. The masked complex spectrogram is then transformed back to the time domain by inverse STFT. This gives us the denoised time-domain signal.

Therefore, all models are expected to take magnitude spectrograms as input, that is, tensors of shape (batch, n_fft // 2 + 1, sequence_length), and to output tensors of the same shape, corresponding to the mask. The STFT parameters are set in the `preprocessing` section of the configuration file, described in the [training guide](training.md).

## Available architectures

The architecture is selected with the `model_name` attribute of the `model` section. Model names are case-insensitive.

| `model_name` | Architecture | Deployment |
|:-------------|:-------------|:-----------|
| `stft_tcnn_medium_sigmoid` | STFT-TCNN | Supported |
| `convlstm` | ConvLSTMDenoiser | Not supported yet |
| `custom` | Your own architecture, defined in [custom.py](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/pt/src/models/custom.py) | Depends on your model |

The `model_specific` section of the configuration file lets you modify parameters of the selected architecture. It contains different attributes for different models. These attributes are described below, and in the docstring of the appropriate model class found in [models/](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/speech_enhancement/pt/src/models).

### STFT-TCNN

The TCNN is a time-domain speech enhancement temporal convolutional model proposed in 2019 by Pandey and Wang in the paper [TCNN: Temporal Convolutional Neural Network for Real-Time Speech Enhancement in the Time Domain](https://ieeexplore.ieee.org/document/8683634).

Time-domain models do not perform well when quantized to 8-bit integer precision. Therefore, several modifications were made to the model to make it work in the frequency domain. Mainly, the convolutional encoder and decoder described in the paper were removed, keeping only the main TCN part of the model, and the encoder/decoder pair was substituted with STFT preprocessing and inverse STFT postprocessing.

This means that the model takes magnitude spectrogram frames as input, and outputs a mask of the same dimension. Inference is then performed by applying this output mask to the complex spectrogram corresponding to the input, and performing inverse STFT on the masked complex spectrogram to retrieve the corresponding time-domain denoised signal.

Example `model` and `model_specific` sections:

```yaml
model:
  model_name: stft_tcnn_medium_sigmoid

model_specific:
  n_blocks: 2
  num_layers: 3
  in_channels: 257
  tcn_latent_dim: 512
  init_dilation: 2
  mask_activation: "sigmoid"
```

- `n_blocks`: Number of TCN blocks.
- `num_layers`: Number of residual blocks per TCN block. The maximum dilation factor is equal to (`init_dilation`^`num_layers` - 1).
- `in_channels`: Number of input channels. Should be `n_fft` // 2 + 1.
- `tcn_latent_dim`: Number of channels in intermediary Conv1D layers in TCN blocks.
- `init_dilation`: Initial dilation factor. The dilation factor in each residual block is `init_dilation`^(i-1). The maximum dilation factor is equal to (`init_dilation`^`num_layers` - 1).
- `mask_activation`: Must be `tanh` or `sigmoid`. Activation function for the output of the model. Sigmoid activation tends to provide models that remove more noise, but degrade speech more.

### ConvLSTMDenoiser

The ConvLSTMDenoiser is a simple recurrent architecture consisting of a single-layer 1D pointwise convolutional encoder, followed by a stack of LSTM layers, ending with a single-layer 1D pointwise convolutional decoder.

Much like the STFT-TCNN, the ConvLSTMDenoiser operates in the frequency domain, takes magnitude spectrogram frames as input and outputs a mask that is then applied to the magnitude spectrogram.

**This model cannot currently be deployed.** You can still train, evaluate, and benchmark it.

Example `model` and `model_specific` sections, using the default values of the model class:

```yaml
model:
  model_name: convlstm

model_specific:
  lstm_hidden_size: 256
  num_lstm_layers: 2
  in_channels: 257
  out_channels: 257
  mask_activation: "sigmoid"
```

- `lstm_hidden_size`: Hidden dimension of each LSTM layer.
- `num_lstm_layers`: Number of LSTM layers.
- `in_channels`: Number of input channels. Should be `n_fft` // 2 + 1.
- `out_channels`: Number of output channels. Should also be `n_fft` // 2 + 1.
- `mask_activation`: Must be `tanh` or `sigmoid`. Activation function for the output of the model. Sigmoid activation tends to provide models that remove more noise, but degrade speech more.

### Custom models

You can train your own model rather than an architecture from the model zoo. Define your model architecture under the `Custom` class provided in [custom.py](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/pt/src/models/custom.py), keep the `get_custom()` factory function, and set the `model_name` attribute to `custom`:

```yaml
model:
  model_name: custom

model_specific:
  # Your custom model parameters here
```

You can set parameters for your custom model directly from the configuration file by putting them in the `model_specific` section. These parameters must be valid inputs for the `__init__()` method of your model.

**Custom models must accept tensors of shape (batch, n_fft // 2 + 1, sequence_length) as input, corresponding to magnitude spectrograms, and output a mask of the same shape.**

For a step-by-step example, see [How to define and train a custom speech enhancement model](../tutorials/how_to_define_and_train_my_own_model_se.md).

## Pretrained models

The [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models) contains speech enhancement models trained on public datasets following the [training guide](training.md). Currently, only models trained on the [CSTR VCTK + DEMAND, a.k.a. Valentini](https://datashare.ed.ac.uk/handle/10283/2791) dataset are available. The configuration files used to train the models are also available. You can also find footprints and performance information for each model there.

### Using a pretrained model without a model file

For services other than training, if `model_path` is left empty, the model zoo downloads the pretrained model identified by the following attributes of the `model` section:

```yaml
model:
  model_name: stft_tcnn_medium_sigmoid
  pretrained_dataset_name: valentini
  input_shape: (1,257,40)
  model_precision: w8a8_ptq
```

- `model_name`: Name of the pretrained model architecture.
- `pretrained_dataset_name`: Dataset used to train the model. If left empty, the value of `dataset_name` in the `dataset` section is used.
- `input_shape`: Input shape of the model, without the batch dimension. `(1,257)` designates a model with a dynamic sequence length axis, and `(1,257,40)` a model with a static sequence length of 40 frames.
- `model_precision`: `float32` or `w8a8_ptq`. For the `quantization` service and the chains that include it, `float32` is always used. For other services, the default is `w8a8_ptq`.

The following pretrained models are available:

| `model_name` | `pretrained_dataset_name` | `input_shape` | `model_precision` |
|:-------------|:--------------------------|:--------------|:------------------|
| `stft_tcnn_medium_sigmoid` | `valentini` | `(1,257)` | `float32` |
| `stft_tcnn_medium_sigmoid` | `valentini` | `(1,257)` | `w8a8_ptq` |
| `stft_tcnn_medium_sigmoid` | `valentini` | `(1,257,40)` | `w8a8_ptq` |

Use the model with a static input shape, `(1,257,40)`, for benchmarking and deployment.
