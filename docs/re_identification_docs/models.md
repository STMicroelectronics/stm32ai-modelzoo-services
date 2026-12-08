# Re-Identification (ReID) STM32 models

The ReID use case provides image models that produce feature embeddings used to compare people across images. Model selection and input preprocessing must match the model configuration used for training or checkpoint export. The following model families are available in the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models).

- MobileNet v2
- OsNet

## 1. Selecting a model

Models are selected in the `model` section of the [ReID user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/re_identification/user_config.yaml). You can build a model by its `model_name`, use a supported pretrained checkpoint by name, or provide a model file with `model_path`. Use one model source at a time.

The ReID model input is an RGB image. `input_shape` uses the channels-last format `(height, width, channels)`. The example configuration uses `(256, 128, 3)`; configure `preprocessing` to match the model's expected resizing, color order, and rescaling.

```yaml
model:
  model_name: mobilenetv2_a035
  input_shape: (256, 128, 3)
  pretrained: True

dataset:
  dataset_name: deepsportradar
```

`pretrained` controls pretrained initialization when building a model for training. See [ReID training](training.md) for the training workflow and details.

## 2. Available model architectures

The registered ReID model names are:

- **MobileNetV2**: `mobilenetv2_a035`, `mobilenetv2_a100`
- **OSNet**: `osnet_a025`, `osnet_a100`

The `a` suffix on MobileNet and OSNet names denotes the width multiplier (for example, `a025` is 0.25 and `a100` is 1.0). Smaller multipliers generally produce smaller models. The available architecture list does not imply that a pretrained checkpoint exists for every model, dataset, input shape, or precision combination.

## 3. Selecting a pretrained checkpoint by name

For supported evaluation, prediction, benchmarking, and deployment configurations, the service can resolve a pretrained model from the checkpoint registry without a local `model_path`. Set `model_name`, `input_shape`, `pretrained_dataset_name`, and `model_precision` in the `model` section. See the [ReID example configurations](../../re_identification/config_file_examples).

```yaml
model:
  model_name: mobilenetv2_a035
  input_shape: (256, 128, 3)
  pretrained_dataset_name: deepsportradar
  model_precision: w8a8_ptq
```

- `pretrained_dataset_name` identifies the dataset used for the checkpoint. The current ReID checkpoint registry contains `deepsportradar` models. Set this explicitly to select a checkpoint independently of `dataset.dataset_name`.
- `model_precision` selects the checkpoint precision: `float32` for a floating-point Keras model or `w8a8_ptq` for an 8-bit post-training-quantized TFLite model. When omitted in modes that load a model, the default is `w8a8_ptq`.
- Checkpoint availability is specific to the combination of model name, dataset, input shape, and precision. The registry currently includes `mobilenetv2_a035`, `mobilenetv2_a100`, `osnet_a025`, and `osnet_a100` checkpoints for `deepsportradar` at `(256, 128, 3)`, in `float32` and `w8a8_ptq` variants.

## 4. Using a model file

If you have a compatible model file instead of using a registered checkpoint, specify its path with `model_path` for an operation mode that accepts a model file. For example:

```yaml
model:
  model_path: <path-to-your-reid-model>
```

Depending on the model and operation mode, supported formats include Keras (`.keras`), TensorFlow Lite (`.tflite`), and ONNX (`.onnx`). In the ReID benchmarking configuration documented in [benchmarking](benchmarking.md), use the checkpoint-by-name fields instead; `model_path` is not required there.

## 5. Quick selection guide

- Use a smaller width multiplier, such as MobileNetV2 `a035` or OSNet `a025`, when model size and resource use are priorities.
- Try wider variants or other registered architectures when you want to compare model capacity and benchmark results.
- For named pretrained checkpoints, select only combinations available in the checkpoint registry. For all other architectures, use the training workflow or provide a compatible model file where supported.

Always verify that the chosen model and precision are supported by the target device, and benchmark on the intended STM32 board. See [benchmarking](benchmarking.md) for setup instructions.