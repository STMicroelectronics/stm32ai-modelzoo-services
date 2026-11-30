# Neural Style Transfer STM32 models

## Registered model type

The neural style transfer services currently recognize `xinet_a75_noomp` as their model type. This value is used by prediction post-processing for xinet_a75_noomp outputs. 

You can provide a compatible local model through `model.model_path`; the depth-estimation prediction flow supports TensorFlow Lite (`.tflite`) and ONNX (`.onnx`) models. Other architectures and model files may require compatible input/output layouts and task-specific post-processing, so validate them with the prediction examples before use.

## Pretrained models shared by the ST Edge AI Model Explorer

The service registry currently contains three FastDepth TFLite variants, keyed by the pretrained dataset tag (`coco_picasso_muse`), input shape, and precision (`w8a8_ptq`):

| Artifact | Input resolution | Format | Public URL |
|---|---:|---|---|
| `xinet_a75_noomp_coco_picasso_muse_160x160x3_w8a8_ptq.tflite` | 160x160 | INT8 TFLite | [Download](https://edgeai.st.com/model-explorer/model) |

The table links directly to the public TFLite artifacts. Each resolution folder in the ST Edge AI Model Explorer also contains a YAML configuration for that artifact. The service registry looks up a pretrained model by the values in the service configuration and loads the matching artifact from the configured checkpoint in the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models).


## Selecting a pretrained variant

For registry-based loading, set `model_name: xinet_a75_noomp`, `pretrained_dataset_name: coco_picasso_muse`, `input_shape: [160,160,3]` to one of the listed shapes, and `model_precision: w8a8_ptq`. The checked-in prediction and benchmarking examples provide complete configurations. To use a different local model file instead, set `model_path` and use a format supported by the depth-estimation prediction flow.