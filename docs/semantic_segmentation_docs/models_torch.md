# Semantic Segmentation PyTorch Models

Use the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models) to browse STM32 AI models and find candidates for your application and target. Before choosing a model, check that it is supported by your target and validate its accuracy, latency, and memory use in your deployment setup.

This page describes the PyTorch semantic-segmentation models registered in this service. For training setup and dataset configuration, see [training_torch.md](training_torch.md). 

## Registered models

Set `model.framework` to `torch` and choose one of the following `model_name` values:

| `model_name` | Model |
|---|---|
| `stdcv1_pt` | STDCv1 segmentation model using an STDCNet813 backbone |
| `st_stdcv1_decomposed_pt` | Low-rank decomposed STDCv1 segmentation model |
| `bisenetv2_pt` | BiSeNetV2 segmentation model |

These are the model names registered by the PyTorch semantic-segmentation service. See the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models) for published model artifacts and performance information.

## Input shape and class count

PyTorch input shapes use channel-first order: `[channels, height, width]`. The number of output classes is taken from `dataset.num_classes`.

For example:

```yaml
model:
  framework: torch
  model_name: stdcv1_pt
  input_shape: [3, 320, 320]
  model_type: ""             # retained for shared config parsing
  pretrained: true
  pretrained_dataset_name: cocostuff

dataset:
  dataset_name: cocostuff
  num_classes: 171
```

`model_type` is retained in the example configuration for shared parsing; the PyTorch model wrapper selects the architecture by `model_name`.

## Pretrained checkpoints

The service provides float32 PyTorch checkpoints for `cocostuff` and `cocostuff_person` at these input sizes:

- `[3, 256, 256]`
- `[3, 320, 320]`
- `[3, 352, 352]`
- `[3, 640, 640]`

For a registered checkpoint, set `pretrained: true` and choose the matching `pretrained_dataset_name` and `input_shape`. The checkpoint lookup uses the model name, pretrained dataset, input shape, and model precision; a matching checkpoint must be available for that combination.

The `pretrained_dataset_name` determines which task-specific checkpoint is loaded. It is separate from `dataset.dataset_name`, which determines the dataset loader and label mapping used for the current run.

To load a local `.pth` state-dict checkpoint instead of the automatically selected checkpoint, provide `model.model_path` while enabling `pretrained`:

```yaml
model:
  framework: torch
  model_name: stdcv1_pt
  input_shape: [3, 320, 320]
  pretrained: true
  pretrained_dataset_name: cocostuff
  model_path: ./checkpoints/my_stdc_weights.pth
```

The checkpoint must match the selected model architecture and class count. The `.pth` training checkpoints contain model weights (a PyTorch state dict), not optimizer state. Use `model_name` to construct the model before loading those weights.

## Export for deployment

The PyTorch trainer exports the trained model to ONNX. The ONNX model is then used by the [quantization](quantization.md), [evaluation](evaluation.md), [benchmarking](benchmarking.md), and [deployment](deployment.md).
