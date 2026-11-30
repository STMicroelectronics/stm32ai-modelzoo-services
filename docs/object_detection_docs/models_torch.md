# Object Detection STM32 models (PyTorch)

The STM32 model zoo includes several PyTorch-based models for object detection use cases, converted to ONNX format and optimized for STM32N6 NPU deployment. The models are trained on MS COCO, COCO person, or Pascal VOC, and quantized using QDQ INT8 quantization.

**Explore the complete PyTorch model zoo with pre-trained models optimized for STM32N6.**

## Model Families

You can get comprehensive footprints and performance information for each model family in the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models):

### Single Shot Detector (SSD) Models
SSD is a well-established single-stage object detection framework that predicts bounding boxes and class probabilities from multiple feature maps at different scales. All the SSD variants use MobileNet backbones; the SSDLite variants replace the standard SSD heads with lighter depthwise separable convolutions.
- `ssd_mobilenetv1_pt` – Standard SSD heads with a MobileNetV1 backbone; a stronger baseline than SSDLite at the cost of more computation.
- `ssd_mobilenetv2_pt` – Standard SSD heads with a MobileNetV2 backbone, with more representational capacity than the SSDLite variants.
- `ssdlite_mobilenetv1_pt` – SSDLite with a MobileNetV1 backbone; depthwise separable convolutions reduce computation while keeping multi-scale detection.
- `ssdlite_mobilenetv2_pt` – SSDLite with a MobileNetV2 backbone; inverted residual blocks and linear bottlenecks improve efficiency and accuracy over MobileNetV1.
- `ssdlite_mobilenetv3small_pt` – SSDLite with a MobileNetV3-Small backbone, for very low-latency use cases.
- `ssdlite_mobilenetv3large_pt` – SSDLite with a MobileNetV3-Large backbone; higher accuracy than MobileNetV3-Small while staying mobile-friendly.

### ST_YOLOD Models
ST_YOLOD is an STMicroelectronics in-house object detection model family, designed for low-latency and low-memory deployment while keeping a competitive detection performance on MS COCO and COCO person. It combines a highly compressed STResNet backbone, a modified YOLOX neck, and a YOLOX head. The architecture is described in [this paper](https://arxiv.org/abs/2601.05364). The `model_name` to use in the configuration file ends with `_actrelu_pt`.
- `st_yolodv2milli_pt` (`model_name: st_yolodv2milli_actrelu_pt`) – Ultra-lightweight variant.
- `st_yolodv2tiny_pt` (`model_name: st_yolodv2tiny_actrelu_pt`) – Slightly larger and more accurate variant.

**Feel free to explore the model zoo and get pre-trained models in the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models).**
For training and deployment guidance, refer to the STM32 AI model zoo documentation.
