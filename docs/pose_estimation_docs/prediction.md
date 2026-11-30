# Pose Estimation STM32 model prediction

The prediction service runs a pose estimation model on a set of images and draws the predicted keypoints, and the skeleton when it is known, on each image. For `yolo_mpe` and `hand_spe` models, it also draws the bounding box of each pose. It accepts a TensorFlow Lite (`.tflite`), ONNX (`.onnx`), or Keras (`.keras`) model, either a pretrained model of the zoo selected by name or your own model file. Keras models are limited to the `heatmaps_spe` and `spe` model types.

## 1. Configure the YAML file

Use the `prediction` mode of [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/user_config.yaml), or update one of the example files:

- [prediction_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/prediction_config.yaml): hand landmarks (`hand_spe`).
- [prediction_head_spe_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/prediction_head_spe_config.yaml): head landmarks (`head_spe`).
- [prediction_n6_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/prediction_n6_config.yaml): YOLOv8n pose (`yolo_mpe`) with the STM32N6 target.

The example below uses your own model file:

```yaml
operation_mode: prediction

model:
   model_type: <model-type>                  # spe, hand_spe, head_spe, heatmaps_spe, yolo_mpe
   model_path: <path-to-a-Keras-or-TFlite-or-ONNX-model-file>

dataset:
   dataset_name: custom_dataset              # coco, custom_coco, or custom_dataset
   keypoints: <model-number-of-keypoints>
   class_names: [<model-class-name>]         # person, hand, or head to draw the known skeleton
   prediction_path: <path-to-the-images-to-predict>

preprocessing:
   rescaling: { scale: 1/127.5, offset: -1 }
   resizing:
      aspect_ratio: fit
      interpolation: nearest
   color_mode: rgb

postprocessing:
   kpts_conf_thresh: 0.15
   # Also required for yolo_mpe:
   # confidence_thresh: <score-threshold>
   # NMS_thresh: <nms-threshold>
   # max_detection_boxes: <max-number-of-poses>
```

- `model_type` is required, also when you use `model_path`. Instead of `model_path`, you can select a pretrained model by name, as in [prediction_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/prediction_config.yaml): `model_name`, `input_shape`, `model_precision`, and the dataset of the pretrained weights (`dataset_name` and `dataset_subsetname`). `model_name` and `model_path` cannot be used together. See the [Models guide](models.md).
- `preprocessing` must be identical to the one used for training the model, with `aspect_ratio` set to `fit` or `padding`.
- `keypoints` and `class_names` are required. The first class name and the number of keypoints select the skeleton to draw: the built-in skeletons are `person` (17 or 13 keypoints), `hand` (21), and `head` (468 or 478). For another skeleton, set `dataset.skeleton_connections`, see the [Datasets guide](datasets.md); otherwise only the keypoints are drawn.
- `prediction_path` is the folder that contains the images to predict. The label files are not needed.
- `kpts_conf_thresh` is the confidence threshold of the keypoints: the keypoints above it are drawn in white and linked by the skeleton, the others in red.
- For `yolo_mpe` models, `confidence_thresh` is the score threshold of the detections, `NMS_thresh` is the non-maximum suppression threshold, and `max_detection_boxes` is the maximum number of poses per image.

### Run the inference with STEdgeAI

If you use a quantized TFLite or ONNX model, the `prediction.target` attribute can be `host` (the default), `stedgeai_host`, or `stedgeai_n6`. With `stedgeai_n6`, STEdgeAI generates the C code of the model, loads it on the STM32N6 board, and validates it there. See [prediction_n6_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/prediction_n6_config.yaml) for a complete example. The `prediction` and `tools` sections look like this for the N6:

```yaml
prediction:
   profile: default
   input_type: uint8       # int8 / uint8 / float32
   output_type: int8       # int8 / uint8 / float32
   input_chpos: chlast     # chlast / chfirst
   output_chpos: chlast    # chlast / chfirst
   target: stedgeai_n6     # host, stedgeai_host, stedgeai_n6

tools:
   stedgeai:
      path_to_stedgeai: C:/ST/STEdgeAI/<x.y>/Utilities/windows/stedgeai.exe
```

> [!NOTE]
> Currently, the poses drawn on the images are computed by the interpreter of the host, whatever the value of `prediction.target`.

### Hydra and MLflow settings

The `mlflow` and `hydra` sections must be present in the configuration file. Every run creates a uniquely named experiment folder, based on the date and time of the run:

```yaml
hydra:
   run:
      dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}

mlflow:
   uri: ./experiments_outputs/mlruns
```

## 2. Launch the prediction

If you modified [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/user_config.yaml), run the following command from the `pose_estimation/` folder:

```bash
python stm32ai_main.py
```

If you updated [prediction_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/pose_estimation/config_file_examples/prediction_config.yaml), run:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name prediction_config.yaml
```

The annotated images are saved as `<image-name>.png` in the `predictions` folder of the experiment folder `experiments_outputs/<date_time>/`.

By default (`general.display_figures: True`), every annotated image is also displayed in a window, and the run waits for a key press before it goes on with the next image. To predict a whole folder without interruption, add this section to your configuration file:

```yaml
general:
   display_figures: False
```
