# Image Classification training

Image classification training is supported with both TensorFlow and PyTorch. Choose the framework that matches the models and deployment workflow you plan to use.

- For TensorFlow, follow the [TensorFlow training](training_tf.md). It demonstrates training with a custom image-folder dataset and the Keras/TFLite workflow.
- For PyTorch, follow the [PyTorch training](training_torch.md). It covers ImageNet and compatible custom datasets, using the PyTorch/ONNX workflow.

Both guides explain dataset preparation, configuration, model selection, and training.

```{toctree}
:maxdepth: 1
:caption: Training guides

TensorFlow <training_tf>
PyTorch <training_torch>
```