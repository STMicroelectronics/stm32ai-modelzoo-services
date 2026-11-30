# How to fine-tune a time series regression learner

TSR can continue training a compatible tsai `.pkl` learner on a new dataset. The pretrained models available in the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models) are ONNX artifacts, which cannot be used as trainable learners in this workflow; first obtain a compatible `.pkl` export from a TSR training run.

## 1. Prepare a compatible dataset

Prepare separate training, validation, and test data with the same channel order, sequence length, and number and meaning of targets as the learner. The [TSR dataset tutorial](how_to_prepare_my_own_tsr_dataset.md) shows how to create NPZ files.

Preserve the learner's input preprocessing. When `standardization: true`, TSR recomputes statistics from the configured training split, so changing the training data changes the statistics. If the learner requires previously calculated statistics, apply those statistics consistently to the data yourself and configure preprocessing accordingly; the exported model does not embed them.

## 2. Configure training

Copy [training_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/config_file_examples/training_config.yaml) to `time_series_regression/` as `finetune_tsr.yaml`. Replace the entire `model` section with the path to the saved learner:

```yaml
model:
  model_path: /path/to/trained_learner.pkl

operation_mode: training
```

Set the new dataset paths, preprocessing, optimizer, and epochs. Do not leave `model_name` in the same section: it is mutually exclusive with `model_path`. The trainer replaces the learner's dataloaders with the configured dataset; it does not automatically change the learner's input or output dimensions.

## 3. Run and evaluate

From `time_series_regression/`, run:

```bash
python stm32ai_main.py --config-path . --config-name finetune_tsr.yaml
```

The run writes an updated `.pkl` learner and an ONNX export under `experiments_outputs/<timestamp>/saved_models/`. Evaluate the ONNX model on the held-out test data with the same preprocessing and statistics; see the [evaluation guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_regression_docs/evaluation.md).
