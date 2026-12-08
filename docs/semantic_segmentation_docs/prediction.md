# Semantic Segmentation prediction

The semantic-segmentation prediction service applies a trained model to images and predicts a class for each pixel. Use it to inspect images without annotation masks. To measure accuracy against ground-truth masks, use [evaluation](evaluation.md).

The service supports both TensorFlow and PyTorch models. Choose the framework used by your model and start from its prediction configuration:

- [TensorFlow prediction configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples/prediction_config.yaml)
- [PyTorch STDC prediction configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/stdc/prediction_config.yaml)

## 1. Configure the YAML file

Set `operation_mode: prediction` and point `dataset.prediction_path` to a directory of input images. Prediction does not require annotation masks. Keep the model name or model path, input shape, class information, and preprocessing settings compatible with the model.

The configuration fields differ by framework:

- **TensorFlow:** The example selects `st_deeplabv3_mnv2_a050_s16_asppv2` and uses a channels-last input shape, `(height, width, channels)`. Set `dataset.class_names` to the model's classes and configure `preprocessing.rescaling` and `preprocessing.resizing` as required. See [TensorFlow models](models_tf.md) and [TensorFlow datasets](datasets_tf.md).
- **PyTorch:** The example selects `stdcv1_pt` with the COCO-Stuff checkpoint and uses a channel-first input shape, `[channels, height, width]`. Configure the `preprocessing.mean` and `preprocessing.std` normalization values for the model. See [PyTorch models](models_torch.md) and [PyTorch datasets](datasets_torch.md).

For either framework, set `dataset.prediction_path` to the directory containing the images to predict. Use preprocessing and class settings that match the model and dataset.

This example uses the PyTorch parameters as active YAML. TensorFlow alternatives are shown as comments within the corresponding sections; replace the active values with the relevant alternatives when configuring a TensorFlow model. The linked configuration files contain complete examples.

```yaml
operation_mode: prediction

model:
  framework: torch
  model_name: stdcv1_pt
  pretrained: true
  pretrained_dataset_name: cocostuff
  input_shape: [3, 320, 320] # PyTorch uses channel-first: [channels, height, width]
  model_type: ""
  # TensorFlow alternatives (omit framework):
  # model_type: deeplab
  # model_name: st_deeplabv3_mnv2_a050_s16_asppv2
  # input_shape: (256, 256, 3) # TensorFlow uses channels-last: (height, width, channels)
  # model_precision: float32

dataset:
  dataset_name: cocostuff
  num_classes: 171
  prediction_path: ./datasets/coco/images/val2017
  num_workers: 4
  # TensorFlow alternatives:
  # dataset_name: coco_voc
  # dataset_subsetname: person
  # class_names: ["background", "person"] # Match the model's class labels and order
  # prediction_path: ./datasets/person_COCO2017_VOC2012/pred

preprocessing:
  mean: [0.4696, 0.4464, 0.4071]
  std: [0.2746, 0.2701, 0.2851]
  color_mode: rgb
  # TensorFlow alternatives (match the model's training preprocessing):
  # rescaling:
  #   scale: 1/127.5
  #   offset: -1
  # resizing:
  #   interpolation: bilinear
  #   aspect_ratio: fit
  # color_mode: rgb
```

`hydra.run.dir` sets the experiment output directory. In the examples, the timestamp gives each run a unique directory. `mlflow.uri` specifies where MLflow files are saved.

## 2. Launch the prediction

Run the command from the `semantic_segmentation` service directory, using the configuration for your framework.

TensorFlow:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name prediction_config.yaml
```

PyTorch:

```bash
python stm32ai_main.py --config-path ./config_file_examples_pt/stdc/ --config-name prediction_config.yaml
```

## 3. Visualize the prediction results

The service saves a visualization for each input image, showing the original image, colorized segmentation map, and overlay, in the run's `predictions` directory under `experiments_outputs/<date-and-time>/`.

Set `general.display_figures: true` to also display the visualizations interactively while the service runs. Leave it `false` to save the results without opening display windows.
