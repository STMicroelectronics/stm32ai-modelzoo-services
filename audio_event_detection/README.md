# Audio Event Detection (AED) STM32 model zoo

Audio Event Detection (AED) recognizes and classifies sounds from the environment — such as alarms, baby crying, or sneezing — enabling context-aware embedded applications on STM32 devices.

This page takes you from a dataset to a trained, quantized, and evaluated model with as few configuration changes as possible. Every service is selected with the `operation_mode` attribute of a YAML file and launched with the same command. AED models are supported with TensorFlow.

## Before you start

1. Set up your Python environment as described in [Getting started](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/getting_started.md).
2. Run all commands from the `audio_event_detection/` folder:

   ```bash
   cd stm32ai-modelzoo-services/audio_event_detection
   ```

3. Pretrained models are loaded by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models).
### Key settings

| | |
|:--|:--|
| Example configurations | [config_file_examples/](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/audio_event_detection/config_file_examples) |
| Full user configuration | [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/user_config.yaml) |
| Model names | `yamnet_e256`, `miniresnetv2_s1`, ... |
| `model.input_shape` | `(n_mels, patch_length, 1)`, e.g. `(64, 96, 1)`. Must match the `feature_extraction` section. |
| Input preprocessing | `preprocessing` (resampling, silence removal) and `feature_extraction` (log-mel spectrogram patches) |
| Trained model | `.keras` |
| Quantized model | `.tflite` (`TFlite_converter`) or QDQ `.onnx` (`Onnx_quantizer`) |

The `preprocessing` and `feature_extraction` sections must be identical for training, evaluation, quantization, and deployment of a given model. Each pretrained model of the ST Edge AI Model Explorer comes with the configuration file used to train it, from which you can copy these sections.

The available models and how to select them are listed in the [Models guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/audio_event_detection_docs/models.md).

### How a run works

```bash
python stm32ai_main.py --config-path <config-folder> --config-name <config-file>.yaml
```

- Without `--config-path` and `--config-name`, [`user_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/user_config.yaml) is used.
- Each run creates `experiments_outputs/<date_time>/`, which contains the log `stm32ai_main.log`, trained models in `saved_models/`, and quantized models in `quantized_models/`.
- Any YAML value can be overridden on the command line, for example `training.epochs=2` or `operation_mode=evaluation`.
- Relative paths are resolved from the folder you run the command in. Use absolute paths for datasets and models if you run from elsewhere.

## Prepare your dataset

Datasets must be in the ESC format of [ESC-50](https://github.com/karolpiczak/ESC-50): a folder containing the audio files (all in the same format), and a `.csv` file with at least a `filename` column and a `category` column holding the class label.

```text
ESC-50/
   audio/
      1-100032-A-0.wav
      ...
   meta/
      esc50.csv        # filename,category,...
```

The examples use ESC-10, a subset of ESC-50. Download ESC-50 from [https://github.com/karolpiczak/ESC-50#download](https://github.com/karolpiczak/ESC-50#download) and extract it to `audio_event_detection/datasets/ESC-50/`, which is the path used by the example configurations. Only the classes listed in `dataset.class_names` are used.

If `validation_csv_path` and `validation_audio_path` are empty, `validation_split` (default `0.2`) of the training set is used for validation. If `test_csv_path` and `test_audio_path` are empty, the validation set is used for evaluation.

For your own dataset, set `dataset_name: custom`. FSD50K is also supported and converted automatically; see the [Datasets guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/audio_event_detection_docs/datasets.md).

## 1. Train a model

Edit these keys in [config_file_examples/training_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/config_file_examples/training_config.yaml):

```yaml
model:
  model_name: yamnet_e256
  input_shape: (64, 96, 1)
  pretrained: True                          # start from pretrained weights (transfer learning)

dataset:
  dataset_name: esc10
  class_names: ['dog', 'chainsaw', 'crackling_fire', 'helicopter', 'rain', 'crying_baby', 'clock_tick', 'sneezing', 'rooster', 'sea_waves']
  training_audio_path: /path/to/ESC-50/audio
  training_csv_path: /path/to/ESC-50/meta/esc50.csv
  validation_split: 0.2
```

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```

The trained model is saved as `experiments_outputs/<date_time>/saved_models/best_model.keras`. Yamnet models can only be trained with `pretrained: True`.

More options, such as data augmentation, learning-rate schedules, fine-tuning, and custom models, are described in the [Training guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/audio_event_detection_docs/training.md).

## 2. Evaluate a model

You can evaluate a pretrained model from the ST Edge AI Model Explorer by name, or your own model file with `model.model_path`. Keep `preprocessing` and `feature_extraction` identical to the ones used for training.

[config_file_examples/evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/config_file_examples/evaluation_config.yaml) evaluates the pretrained `yamnet_e256` ESC-10 model. Set `dataset.test_audio_path` and `dataset.test_csv_path` to your ESC-50 dataset and run it. Use `model_precision: w8a8_ptq` to evaluate the quantized version.

To evaluate your own model, replace the `model` section, because `model_name` and `model_path` cannot be used together:

```yaml
model:
  model_path: /path/to/experiments_outputs/<date_time>/saved_models/best_model.keras   # or .tflite / .onnx

dataset:
  dataset_name: esc10
  test_audio_path: /path/to/test/audio
  test_csv_path: /path/to/test.csv
  # Use the same class_names as for training.
```

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name evaluation_config.yaml
```

Patch-level and clip-level accuracies are written to `stm32ai_main.log`, and the confusion matrices to `experiments_outputs/<date_time>/`. Clip-level accuracy aggregates the predictions on all the spectrogram patches of an audio clip. To run a quantized model on an STM32N6 or STM32H7P board instead of the host, set `evaluation.target` to `stedgeai_n6` or `stedgeai_h7p`; see the [Evaluation guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/audio_event_detection_docs/evaluation.md).

## 3. Quantize a model

Quantization needs calibration audio files that are representative of your data and preprocessed the same way as for training.

In [config_file_examples/quantization_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/audio_event_detection/config_file_examples/quantization_config.yaml), set `dataset.quantization_audio_path` and `dataset.quantization_csv_path` to your calibration data. Use `quantization_split` to keep only a fraction of it, for example `0.1` for 10%. To quantize your own model, replace `model_name`, `input_shape`, and `pretrained` with:

```yaml
model:
  model_path: /path/to/experiments_outputs/<date_time>/saved_models/best_model.keras
```

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name quantization_config.yaml
```

The example uses the `Onnx_quantizer`, which saves a QDQ `.onnx` model to `experiments_outputs/<date_time>/quantized_models/`. Set `quantization.quantizer: TFlite_converter` to get an 8-bit `.tflite` model instead. To deploy the model with the STM32 application code, keep `quantization_input_type: int8` and `quantization_output_type: float`.

If no calibration data is provided, the model is quantized with random data. Its accuracy is meaningless, but it can be used to estimate the footprints on target. More options are described in the [Quantization guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/audio_event_detection_docs/quantization.md).

## 4. Run several steps at once

Chained services run consecutive steps with a single configuration file. For example, `chain_tqe` trains, quantizes, and evaluates a model:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tqe_config.yaml
```

`chain_eqe` evaluates a float model, quantizes it, and evaluates the quantized model, so you can compare their accuracy in one run.

## Operation modes

The `operation_mode` attribute defines the service you want to run. In the names of chained modes, `t` = training, `e` = evaluation, `q` = quantization, `b` = benchmarking, `d` = deployment.

| operation_mode attribute | Operations |
|:-------------------------|:-----------|
| `training`               | Train a model from the variety of audio event detection models in the ST Edge AI Model Explorer or your own model |
| `evaluation`             | Evaluate the accuracy of a float or quantized model on a test or validation dataset, on the host or on an STM32N6 or STM32H7P board |
| `quantization`           | Quantize a float model |
| `prediction`             | Predict the classes some audio events belong to using a float or quantized model |
| `benchmarking`           | Benchmark a float or quantized model on an STM32 board |
| `deployment`             | Deploy a model on an STM32 board |
| `chain_tqeb`             | Sequentially: training, quantization of trained model, evaluation of quantized model, benchmarking of quantized model |
| `chain_tqe`              | Sequentially: training, quantization of trained model, evaluation of quantized model |
| `chain_eqe`              | Sequentially: evaluation of a float model,  quantization, evaluation of the quantized model |
| `chain_qb`               | Sequentially: quantization of a float model, benchmarking of quantized model |
| `chain_eqeb`             | Sequentially: evaluation of a float model,  quantization, evaluation of quantized model, benchmarking of quantized model |
| `chain_qd`               | Sequentially: quantization of a float model, deployment of quantized model |

See the [Benchmarking](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/audio_event_detection_docs/benchmarking.md), [Prediction](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/audio_event_detection_docs/prediction.md), and [Deployment](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/audio_event_detection_docs/deployment.md) guides for the other services. AED models can be deployed on the B-U585I-IOT02A, STM32N6570-DK, NUCLEO-U3C5ZI-Q and STM32H7P5I-DK boards.


```{toctree}
:maxdepth: 1

Models <audio_event_detection/models>
Datasets <audio_event_detection/datasets>
Training <audio_event_detection/training>
Evaluation <audio_event_detection/evaluation>
Quantization <audio_event_detection/quantization>
Benchmarking <audio_event_detection/benchmarking>
Prediction <audio_event_detection/prediction>
Deployment <audio_event_detection/deployment>
```
