# Hand Posture models

The pretrained Hand Posture models are available from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models). They are trained on ST ToF sensor data. Two different versions are available one trained on the `st_vl53l8cx_8classes` dataset and another on the `st_vl53l5cx_8classes` dataset.

## Selecting a pretrained model

Select the pretrained model by name in the `model` section of your configuration:

```yaml
model:
  model_name: st_cnn2d_handposture
  input_shape: (8, 8, 2)
  pretrained_dataset_name: st_vl53l8cx_8classes
  model_precision: float32
```

These values match the [benchmarking example configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/hand_posture/config_file_examples/benchmarking_config.yaml). Use the model's dataset, class order, input shape, and preprocessing settings when evaluating or deploying it.

For training a custom model, see [Training](training.md). For STM32 deployment requirements, see [Deployment](deployment.md).
