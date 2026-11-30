# Face Detection deployment

Face Detection deployment is supported on STM32N6 targets: the STM32N6570-DK and NUCLEO-N657X0-Q boards. Follow the shared guide for the hardware setup, tools, YAML configuration, boot modes, and flashing steps:

- [STM32N6 deployment guide](../common/deployment_N6.md)

STM32H7 and STM32MPU deployment is not available for Face Detection: the configuration parser rejects STM32MP targets and the `NUCLEO-H743ZI2` board, and the generated application files are specific to the STM32N6 application code.

## Face Detection specifics

- **Application code:** `deployment.c_project_path` points to the [Face Detection STM32N6 application code](https://github.com/STMicroelectronics/STM32N6-GettingStarted-FaceDetection/blob/main/README.md), provided as the `application_code/face_detection/STM32N6` submodule. Initialize it from the root of the repository:

  ```bash
  git submodule update --init application_code/face_detection/STM32N6
  ```

- **Configuration files:** the shared guide launches `deployment_n6_config.yaml`. For Face Detection, use the files listed below.
- **Model format:** `model_type: yunet` requires an ONNX model (QDQ, 8-bit) and `model_type: facedetect_front` requires a quantized TFLite model. Other combinations stop with a `TypeError`. With `chain_qd`, `Onnx_quantizer` produces an ONNX model, so a `facedetect_front` model must be quantized from a Keras model with `TFlite_converter`.
- **Class names:** `dataset.class_names` is required, for example `[face]`.
- **Preprocessing:** `rescaling` is not needed. `resizing.aspect_ratio` must be `fit` or `crop`, and `color_mode` must be `rgb` or `bgr`. Use the values of the example files.
- **Postprocessing:** `confidence_thresh`, `NMS_thresh`, and `max_detection_boxes` are written to the C header of the application, where `NMS_thresh` is the NMS IoU threshold. A higher `max_detection_boxes` uses more memory on target; the examples use `10`. `IoU_eval_thresh` is required but only used for evaluation, and `crop_stretch_percents` only applies to [prediction](prediction.md).
- **Boards:** `deployment.hardware_setup.output` (`SPI` or `UVCL`) is required for `NUCLEO-N657X0-Q` and not accepted for `STM32N6570-DK`.

## Configuration examples

Ready-to-use YAML examples are available in the Face Detection configuration folder:

- **STM32N6 deployment:** [YuNet](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/face_detection/config_file_examples/deployment_n6_yunet_config.yaml) and [BlazeFace Front](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/face_detection/config_file_examples/deployment_n6_blazeface_config.yaml), both on the STM32N6570-DK board. For the NUCLEO-N657X0-Q board, change `deployment.hardware_setup.board` and set `output` as described in the shared guide.
- **Quantization followed by deployment (`chain_qd`):** [chain_qd_n6_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/face_detection/config_file_examples/chain_qd_n6_config.yaml), for YuNet.

For example, to deploy YuNet, update the file and run:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name deployment_n6_yunet_config.yaml
```
