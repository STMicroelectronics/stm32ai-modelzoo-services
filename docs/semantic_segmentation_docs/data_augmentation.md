# Semantic Segmentation data augmentation

Semantic Segmentation provides separate data-augmentation pipelines for TensorFlow and PyTorch. Their transforms and configuration differ, so follow the guide for your model framework. To understand how augmentation fits into the full workflow, start with the framework's training guide, then read the corresponding augmentation guide below.

- **TensorFlow:** First read [TensorFlow training](training_tf.md) for dataset preparation, YAML configuration, model selection, preprocessing, augmentation, and training. Then see [TensorFlow data augmentation](data_augmentation_tf.md) for the available transforms and their behavior.
- **PyTorch:** You can go through [Pytorch training](training_torch.md) for dataset preparation, YAML configuration, model selection, preprocessing, augmentation, and training.. Current training config examples are available for [STDC](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/stdc/training_config.yaml) and [BiSeNet](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/bisenet/training_config.yaml).

```{toctree}
:maxdepth: 1

TensorFlow <data_augmentation_tf>
```
