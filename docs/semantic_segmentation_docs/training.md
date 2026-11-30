# Semantic Segmentation training

Semantic segmentation training teaches a model to assign a class to each image pixel. Training data therefore consists of images paired with pixel-level annotation masks. TensorFlow and PyTorch workflows are available; choose the framework that matches the model and deployment path you intend to use.

- **TensorFlow:** Follow the [TensorFlow training](training_tf.md) for dataset preparation, YAML configuration, model selection, preprocessing, augmentation, and training.
- **PyTorch:** Follow the [Torch training](training_torch.md) for dataset preparation, YAML configuration, model selection, preprocessing, augmentation, and training.




```{toctree}
:maxdepth: 1
:caption: Training

TensorFlow <training_tf>
PyTorch <training_torch>
```