# Object Detection deployment

Object Detection deployment is supported on STM32N6, STM32H7, and STM32MPU platforms. Hardware requirements, supported model formats, tools, and deployment steps vary by target. Follow the guide for your platform for the applicable setup instructions and configuration:

- [STM32N6 deployment guide](../common/deployment_N6.md)
- [STM32H7 deployment guide](../common/deployment_h7.md)
- [STM32MPU deployment guide](../common/deployment_mpu.md)

## Object Detection specifics

- `model.model_type` is required, also when you use `model_path`. It selects the post-processing adapted to the model architecture.
- The `postprocessing` section is required and sets `confidence_thresh`, `NMS_thresh`, `IoU_eval_thresh`, and `max_detection_boxes`. Higher `max_detection_boxes` values use more memory on target; models are validated with `10`. `yolo_anchors` is only needed for YOLOv2-type models.
- `preprocessing.resizing.aspect_ratio` support depends on the target:

  | Value | Supported targets |
  |---|---|
  | `fit` | All |
  | `crop` | STM32H7, STM32N6 |
  | `padding` | STM32H7 |
  | `full_screen` | STM32N6 |

- On STM32MPU, only `bilinear` interpolation, the `fit` aspect ratio, and the `rgb` color mode are supported.

## Configuration examples

Ready-to-use YAML examples are available in the Object Detection configuration folder:

- **STM32N6 deployment:**
  - [ST YOLOX Nano on STM32N6570-DK](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/deployment_n6_st_yoloxn_config.yaml)
  - [ST YOLO LC v1 on NUCLEO-N657X0-Q](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/deployment_n6_st_yololcv1_config.yaml)
  - [YOLOv2 Tiny](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/deployment_n6_yolov2t_config.yaml)
  - Ultralytics models: [YOLOv8n](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/deployment_n6_yolov8_config.yaml), [YOLO11n](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/deployment_n6_yolo11n_config.yaml), and [YOLO26n](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/deployment_n6_yolo26n_config.yaml)
- **STM32H7 deployment:** [deployment_h7_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/deployment_h7_config.yaml)
- **STM32MPU deployment:** [deployment_mpu_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/deployment_mpu_config.yaml)
- **Quantization followed by deployment (`chain_qd`):** [chain_qd_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/object_detection/config_file_examples/chain_qd_config.yaml), which targets the STM32H747I-DISCO board. For another target, change `deployment.hardware_setup` and `tools` as described in the platform guide.
