# Depth Estimation Prediction

The depth-estimation prediction service runs a compatible depth-estimation model on images and saves a visualization of each predicted depth map. The use case is implemented with TensorFlow tooling. Prediction supports TensorFlow Lite (`.tflite`) and ONNX (`.onnx`) models; Keras models are not registered for prediction.

## 1. Configure the YAML file

Start with the checked-in [prediction configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/depth_estimation/config_file_examples/prediction_config.yaml) or edit [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/depth_estimation/user_config.yaml). The example selects the pretrained FastDepth model and configures its expected 320 × 320 RGB input:

```yaml
general:
  project_name: depth_estimation_fastdepth
  display_figures: False

operation_mode: prediction

model:
  model_type: fast_depth
  model_name: fastdepth
  input_shape: [320, 320, 3]
  model_precision: w8a8_ptq

dataset:
  dataset_name: nyu_depthv2
  prediction_path: ./datasets/nyu_depthv2/pred

preprocessing:
  rescaling:
    scale: 1/255
    offset: 0
  resizing:
    interpolation: bilinear
    aspect_ratio: fit
  color_mode: rgb

mlflow:
  uri: ./experiments_outputs/mlruns

hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

In the `model` section, either select a pretrained model with `model_name`, `input_shape`, and the applicable precision/dataset settings, or provide a compatible local model using `model_path`. The checked-in example uses FastDepth with `model_type: fast_depth`; this is an example configuration, not a limitation to that model alone. The example uses `w8a8_ptq`; make sure the model format, input shape, precision, and preprocessing match your selected model. The prediction wrappers support TFLite and ONNX files.

The `dataset.prediction_path` must point to a directory containing the images to process. The `nyu_depthv2` dataset wrapper is used as the prediction data loader; it does not train a model or require ground-truth depth labels. Use RGB input, as in the checked-in example.

The `preprocessing` section must match the model's expected input. Images are rescaled as `output = scale × input + offset`; for the example, `1/255` with offset `0` maps 8-bit pixel values to `[0, 1]`. The example resizes to 320 × 320 with bilinear interpolation and `aspect_ratio: fit`. Other aspect-ratio values are accepted by the shared configuration parser and use the depth preprocessing crop/pad path; `fit` is the setting used by the provided model configurations.

For host inference, the `prediction` section may be omitted and the target defaults to `host`. To use the configured ST Edge AI target, see the [N6 prediction configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/depth_estimation/config_file_examples/prediction_n6_config.yaml), which provides the target, input/output types, channel positions, and ST Edge AI tool path. Prediction targets supported by the wrappers include `host`, `stedgeai_host`, `stedgeai_n6`, and `stedgeai_h7p`, subject to model and tool compatibility.

Hydra creates a timestamped experiment directory using `hydra.run.dir`; MLflow files are stored at the configured `mlflow.uri`.

## 2. Launch the prediction

Run the command from the `depth_estimation` directory to use its default configuration:

```bash
python stm32ai_main.py
```

To run the checked-in prediction example instead, use:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name prediction_config.yaml
```

## 3. View the results

The service saves a PNG for each input image under `<hydra.run.dir>/predictions`. Each PNG shows the resized input alongside a color-mapped depth prediction. These PNGs are visualizations, not raw metric-depth arrays. The host predictor dequantizes quantized TFLite outputs and normalizes host outputs for display; output inversion is applied when `model_type` is `fast_depth`.

The experiment directory also contains `stm32ai_main.log` and Hydra configuration files. From the `depth_estimation` directory, inspect MLflow records with:

```bash
mlflow ui
```

Open the local address printed by MLflow to browse the logged runs.

