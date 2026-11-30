# How to fine-tune an arc fault detection model on your dataset

Continue training a compatible float Keras model on your own labeled waveforms. The reference checkpoint must match your input shape, preprocessing, and class labels.

## 1. Prepare the data and checkpoint

Prepare separate training, validation, and test CSV files as described in the [AFD dataset tutorial](how_to_prepare_my_own_afd_dataset.md). Select a float `.keras` or `.h5` checkpoint trained for the same input and output structure. Pretrained checkpoints are published in the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models); the [AFD model registry](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/tf/wrappers/models/models_urls.py) lists the available names.

## 2. Configure training

Copy [training_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/training_config.yaml) to `arc_fault_detection/` as `finetune_afd.yaml`. Replace its entire `model` section with the checkpoint path:

```yaml
model:
  model_path: /path/to/compatible_float_model.keras

operation_mode: training
```

Set the `dataset` paths and `class_names` for your data, and match the checkpoint's time-domain or frequency-domain preprocessing. Leave `training.initialize_parameters_from` empty, as in the example: the loaded model already supplies the starting weights. Adjust the training epochs and optimizer for your experiment.

Alternatively, build a registered architecture with `model_name` and set `training.initialize_parameters_from` to a compatible `.keras` or `.h5` model. All layer names, types, and weight shapes must match; an incompatible checkpoint is skipped with a warning rather than partially loaded.

## 3. Run and evaluate

From `arc_fault_detection/`, run:

```bash
python stm32ai_main.py --config-path . --config-name finetune_afd.yaml
```

Check the log to confirm the intended weights were loaded. The trained model is written under `experiments_outputs/<timestamp>/saved_models/`; evaluate it on the held-out test data using the [evaluation guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/arc_fault_detection_docs/evaluation.md).
