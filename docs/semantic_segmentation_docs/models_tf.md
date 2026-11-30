# Semantic Segmentation models (TensorFlow)

Use the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models) to browse STM32 AI models and find candidates for your application and target. Before choosing a model, check that it is supported by your target and validate its accuracy, latency, and memory use in your deployment setup.

The TensorFlow Semantic Segmentation service provides DeepLabV3 models with MobileNetV2 or ResNet-50 backbones.

## DeepLabV3 in this model zoo

DeepLabV3 is a semantic segmentation architecture: it produces a class prediction for each image pixel. In these implementations, a backbone first extracts image features. The Atrous Spatial Pyramid Pooling (ASPP) head then combines features gathered at multiple dilation rates with a global image-pooling branch. A classifier and upsampling layer produce the segmentation output at the input resolution.

### ASPP versions

The `asppv1` and `asppv2` suffixes distinguish the convolution type used in ASPP's multi-rate branches:

- **ASPP v1** uses regular atrous (dilated) convolutions.
- **ASPP v2** uses depthwise-separable atrous convolutions, which separate spatial filtering from channel mixing and are intended to reduce computation compared with regular convolutions. Actual latency and memory use depend on the target and should be measured there.

Both versions retain the ASPP branches at multiple dilation rates and the global-pooling branch. The version suffix refers to ASPP, not to the backbone.

### Backbone choices

- **MobileNetV2 (`mnv2_a050`)** is the more compact backbone option in this catalog. `a050` denotes its 0.50 width multiplier. Choose it as a starting point when model size and compute are priorities.
- **ResNet-50 v1 (`rn50v1`)** is the deeper residual-network backbone option. Consider it when comparing a conventional, larger backbone against MobileNetV2; verify its accuracy, latency, and memory use for your dataset and target.

In each registered model, `s16` means an output stride of 16: the backbone feature map is at one-sixteenth of the input's spatial resolution before the segmentation head upsamples the prediction. All built-in variants listed below use this setting. The `st_` prefix identifies the ST-prefixed registrations; it is distinct from both the backbone and the ASPP version.

## Available model families

| Family | Registered `model_name` | Backbone | ASPP |
|---|---|---|---|
| DeepLabV3 | `deeplabv3_mnv2_a050_s16_asppv1` | MobileNetV2, alpha 0.50 | v1 |
| DeepLabV3 | `deeplabv3_rn50v1_s16_asppv1` | ResNet-50 v1 | v1 |
| ST DeepLabV3 | `st_deeplabv3_mnv2_a050_s16_asppv2` | MobileNetV2, alpha 0.50 | v2 |
| ST DeepLabV3 | `st_deeplabv3_rn50v1_s16_asppv2` | ResNet-50 v1 | v2 |

The model name is selected in the `model` section of the YAML configuration. For example:

```yaml
model:
  model_type: deeplab
  model_name: st_deeplabv3_mnv2_a050_s16_asppv2
  input_shape: (416, 416, 3)
```

The input shape is channels-last: `(height, width, channels)`. The number of output classes is determined by the dataset configuration. Use `model_path` when loading a saved or custom model rather than selecting a built-in architecture.

`custom_model` is also registered for user-provided architectures. See the [TensorFlow training](training_tf.md) and [custom-model wrapper](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/tf/wrappers/models/custom_models/models.py) for configuration details.

## Pretrained checkpoint availability

Pretrained checkpoints are available for `st_deeplabv3_mnv2_a050_s16_asppv2`, trained on the COCO-VOC person subset. The listed artifacts are:

| Artifact | Input resolution | Format | Public URL |
|---|---:|---|---|
| `st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_256x256x3_float32.keras` | 256×256 | Float Keras | 
| `st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_320x320x3_float32.keras` | 320×320 | Float Keras |
| `st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_416x416x3_float32.keras` | 416×416 | Float Keras | 
| `st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x256x256_w8a8_ptq.onnx` | 256×256 | W8A8 PTQ ONNX | 
| `st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x320x320_w8a8_ptq.onnx` | 320×320 | W8A8 PTQ ONNX | 
| `st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x416x416_w8a8_ptq.onnx` | 416×416 | W8A8 PTQ ONNX | 
| `st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x256x256_w4w8a8_ptq.onnx` | 256×256 | W4W8A8 PTQ ONNX |
| `st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x320x320_w4w8a8_ptq.onnx` | 320×320 | W4W8A8 PTQ ONNX |
| `st_deeplabv3_mnv2_a050_s16_asppv2_coco_voc_person_3x416x416_w4w8a8_ptq.onnx` | 416×416 | W4W8A8 PTQ ONNX |

Checkpoint availability is distinct from architecture registration: other registered architectures can be selected for training, but this list does not claim pretrained checkpoints for them. Add the public artifact URLs to the table when they are available.

For deployment, select the artifact that matches the required input resolution and format.

