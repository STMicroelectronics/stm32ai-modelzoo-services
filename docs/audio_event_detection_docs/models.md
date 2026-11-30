# Audio Event Detection models

The ST Edge AI Model Explorer includes several TensorFlow models for the audio event detection (AED) use case, pre-trained on public datasets. Under each model directory, the `ST_pretrainedmodel_public_dataset` directory contains different audio event detection models trained on various public datasets following the [training guide](training.md).

**Feel free to explore the ST Edge AI Model Explorer and get pre-trained models [here](https://edgeai.st.com/model-explorer/models).**

Each pretrained model is provided with the configuration YAML file used to train it. When using pretrained backbones with these models, you will want to use the same preprocessing and feature extraction parameters as in these configuration files. If you are fine-tuning, or training from scratch, you can use whichever preprocessing and feature extraction parameters you want.

## 1. Model families

The following model families are available in the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models)

- MiniResNet v1
- MiniResNet v2
- Yamnet

## 2. Selecting a model

Models are selected in the `model` section of the [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/user_config.yaml) file. There are two broad cases: using a model available in the ST Edge AI Model Explorer by setting its `model_name`, or using a model file by setting `model_path`. These two attributes are mutually exclusive.

When training a model of the zoo, you must specify two attributes:

- `model_name`: the name of the model, for example `yamnet_e256` for Yamnet-256. The full list of available names is given below.
- `input_shape`: the input shape of the model, in the format `(n_mels, patch_length, 1)`. It MUST match the number of mels and the patch length set in the `feature_extraction` section.

The optional `pretrained` attribute loads pretrained weights in the model before it gets trained. If set to True, pretrained weights are loaded, and if set to False, the model is trained from scratch. See [Transfer learning](training.md#53-transfer-learning) for details.

```yaml
model:
  model_name: yamnet_e256
  input_shape: (64, 96, 1)
  pretrained: True # Set to True if you want to use pretrained weights provided in the ST Edge AI Model Explorer
                   # Yamnet-256 can only be used with pretrained weights.
```

### 2.1 Yamnet

```yaml
model:
  model_name: yamnet_e256 # Or yamnet_e512, yamnet_e1024, yamnet_e256_unknownclass
  input_shape: (64, 96, 1)
  pretrained: True # Yamnet models can only be used with pretrained weights.
```

Several Yamnet models are available. The number in the name denotes the size of the embeddings:

- `yamnet_e256`: Yamnet-256, a smaller version of [Yamnet](https://www.kaggle.com/models/google/yamnet/) that outputs embeddings of size 256, and has been stripped of its preprocessing layers.
- `yamnet_e512`: a version of Yamnet with embeddings of size 512.
- `yamnet_e1024`: Yamnet-1024, the original Yamnet, stripped of its preprocessing layers, with embeddings of size 1024.
- `yamnet_e256_unknownclass`: the same model as `yamnet_e256`, but with an additional class corresponding to unknown sounds. Unknown sounds are recognized by this extra class, as opposed to being discriminated by thresholding the output probabilities. See [Out-of-distribution sample detection](deployment.md#3-out-of-distribution-sample-detection).

The versions with embeddings of size 512 and 1024 are too large to fit on STM32U5 or STM32U3, but fit on STM32N6.

Yamnet can only be used with Google's pretrained weights (otherwise it would just be a regular MobileNet v1), hence `pretrained` must be set to True.

Yamnet models expect patches of 64 mels and 96 frames: `feature_extraction.n_mels` must be set to 64 and `feature_extraction.patch_length` to 96.

### 2.2 MiniResNet

```yaml
model:
  model_name: miniresnetv1_s1
  input_shape: (64, 50, 1)
  pretrained: True # Set to True if you want to use pretrained weights provided in the ST Edge AI Model Explorer
```

These are small ResNets, based upon the [Keras implementation](https://keras.io/api/applications/resnet/).

The following values are allowed for `model_name`:

- `miniresnetv1_s1_ap`
- `miniresnetv1_s2_ap`
- `miniresnetv1_s1`
- `miniresnetv1_s2`

The `_s` suffix refers to the number of stacks. More stacks means a larger model.
The `_ap` suffix refers to models with global average pooling before the classification head. This results in a model with a smaller RAM footprint and faster inference time, but which can have worse performance depending on how many channels are present before pooling.

`input_shape` must be given in the format `(n_mels, patch_length, 1)`.
`pretrained` can be either True or False.

### 2.3 MiniResNetV2

```yaml
model:
  model_name: miniresnetv2_s1
  input_shape: (64, 50, 1)
  pretrained: True # Set to True if you want to use pretrained weights provided in the ST Edge AI Model Explorer
```

These are small ResNetV2s, based upon the [Keras implementation](https://keras.io/api/applications/resnet/).

The following values are allowed for `model_name`:

- `miniresnetv2_s1_ap`
- `miniresnetv2_s2_ap`
- `miniresnetv2_s1`
- `miniresnetv2_s2`

The `_s` and `_ap` suffixes have the same meaning as for the MiniResNets.

`input_shape` must be given in the format `(n_mels, patch_length, 1)`.
`pretrained` can be either True or False.

### 2.4 Custom model

If you are training a custom model using the zoo, set `model_name` to `custom`. See [Creating your own custom model](training.md#54-creating-your-own-custom-model).

### 2.5 Using a model file

For operation modes that use a pre-existing model (for example deployment, benchmarking, evaluation, or quantization), set the `model_path` attribute to the model file on your system. For example:

```yaml
model:
  model_path: <path-to-your-model>
    # Change this path to the model you wish to use
```

Depending on the operation mode, the model file may be:

- a Keras model file (float model) with a `.h5` or `.keras` filename extension
- a TFLite model file (quantized model) with a `.tflite` filename extension
- an ONNX model file (float or QDQ model) with a `.onnx` filename extension

The table below summarizes the usage of the `model_path` attribute.

| Operation modes | Model file type |
|:----------------|:----------------|
| `training`, `chain_tqe`, `chain_tqeb` | Keras |
| `evaluation` | Keras, TFLite or ONNX |
| `quantization`, `chain_eqe`, `chain_eqeb`, `chain_qb`, `chain_qd` | Keras or ONNX |
| `prediction` | Keras, TFLite or ONNX |
| `benchmarking` | Keras, TFLite or ONNX |
| `deployment` | TFLite or ONNX (QDQ) |

### 2.6 Using a pretrained checkpoint by name

Instead of downloading a model file and setting `model_path`, the evaluation, prediction, benchmarking and deployment services can fetch a pretrained checkpoint from its name, as done in the [example configuration files](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/audio_event_detection/config_file_examples):

```yaml
model:
  model_name: yamnet_e256
  input_shape: (64, 96, 1)
  pretrained: True
  pretrained_dataset_name: esc10 # Optional, defaults to dataset.dataset_name
  model_precision: w8a8_ptq      # float32 or w8a8_ptq
```

- `pretrained_dataset_name`: name of the dataset the checkpoint was trained on, for example `esc10` or `fsd50k`. If not set, the value of `dataset.dataset_name` is used.
- `model_precision`: `float32` for the float model, or `w8a8_ptq` for the quantized model. For operation modes that do not include training or quantization, it defaults to `w8a8_ptq`.

## 3. Quick selection guide

- **Yamnet**: `yamnet_e256`, `yamnet_e512`, `yamnet_e1024`, `yamnet_e256_unknownclass`. `yamnet_e512` and `yamnet_e1024` are too large for STM32U5 and STM32U3, but fit on STM32N6.
- **MiniResNets**: `miniresnetv1_s1_ap`, `miniresnetv1_s2_ap`, `miniresnetv1_s1`, `miniresnetv1_s2`, `miniresnetv2_s1_ap`, `miniresnetv2_s2_ap`, `miniresnetv2_s1`, `miniresnetv2_s2`. Use the `_ap` variants for a smaller RAM footprint and faster inference.
- **Custom**: `custom`.

Before selecting a model, check if it is supported by your target. Refer to the model READMEs linked above for footprints and inference times.
