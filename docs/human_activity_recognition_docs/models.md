# Human Activity Recognition models

The ST Edge AI Model Explorer provides pretrained Human Activity Recognition models, including `st_ign` and `st_gmp`. Models are trained on ST custom data and public datasets.

## Selecting a pretrained model

Select a model by name in the `model` section of your configuration. For example:

```yaml
model:
  model_name: st_ign
  input_shape: (24, 3, 1)
  pretrained_dataset_name: mobility_v1
  model_precision: float32
```

HAR pretrained checkpoints use `float32` precision. Before using a model, check its dataset, class order, window length, and preprocessing configuration. Keep those settings consistent when evaluating or deploying it.

For training a custom model, see [Training](training.md). For STM32 deployment requirements, see [Deployment](deployment.md).
