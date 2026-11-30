# Object Detection training

Object detection training is supported with both TensorFlow and PyTorch. Choose the framework that matches the models and deployment workflow you plan to use.

- For TensorFlow, follow the [TensorFlow training](training_tf.md). It demonstrates training with the Darknet YOLO, COCO, and Pascal VOC dataset formats and the Keras/TFLite workflow.
- For PyTorch, follow the [PyTorch training](training_torch.md). It covers COCO-format datasets (and Pascal VOC for SSD models) and the PyTorch/ONNX workflow.

Both guides explain dataset preparation, configuration, model selection, and training. The dataset formats and their required attributes are described in the [datasets guide](datasets.md).

```{toctree}
:maxdepth: 1
:caption: Training guides

TensorFlow <training_tf>
PyTorch <training_torch>
```
