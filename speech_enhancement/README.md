# Speech Enhancement STM32 model zoo

Speech Enhancement reduces background noise and improves voice clarity in audio signals, enabling applications such as voice commands, hearing aids, and communication systems on STM32 devices.

This page takes you from a dataset to a trained, quantized, and evaluated model with as few configuration changes as possible. Every service is selected with the `operation_mode` attribute of a YAML file and launched with the same command. Speech enhancement models are supported with PyTorch.

## Before you start

1. Set up your Python environment as described in [Getting started](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/getting_started.md).
2. Run all commands from the `speech_enhancement/` folder:

   ```bash
   cd stm32ai-modelzoo-services/speech_enhancement
   ```

3. Pretrained models are loaded by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models).

### Key settings

| | |
|:--|:--|
| Example configurations | [config_file_examples/](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/speech_enhancement/config_file_examples) |
| Full user configuration | [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/user_config.yaml) |
| Model names | `stft_tcnn_medium_sigmoid`, `custom` |
| `model.input_shape` | `(1, n_fft // 2 + 1)`, e.g. `(1,257)`, for a model with a dynamic sequence length. `(1,257,40)` designates the static-shape model used for benchmarking and deployment. Must match `preprocessing.n_fft`. |
| Input preprocessing | `preprocessing` (resampling, optional peak normalization, STFT magnitude spectrogram). The model outputs a mask that is applied to the complex spectrogram before inverse STFT. |
| Trained model | `.onnx`, plus a `.pth` PyTorch state dict |
| Quantized model | int8 QDQ `.onnx` (ONNX Runtime quantizer), with a dynamic and a static input shape |

The `preprocessing` section must be identical for training, evaluation, quantization, and deployment of a given model. Each pretrained model of the ST Edge AI Model Explorer comes with the configuration file used to train it, from which you can copy this section.

The available models and how to select them are listed in the [Models guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/speech_enhancement_docs/models.md).

### How a run works

```bash
python stm32ai_main.py --config-path <config-folder> --config-name <config-file>.yaml
```

- Without `--config-path` and `--config-name`, [`user_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/user_config.yaml) is used.
- Each run creates `experiment_outputs/<date_time>/`, which contains the log `stm32ai_main.log`, and the trained and quantized models in `saved_models/`.
- Any YAML value can be overridden on the command line, for example `training.epochs=2` or `operation_mode=evaluation`.
- Relative paths are resolved from the folder you run the command in. Use absolute paths for datasets and models if you run from elsewhere.

## Prepare your dataset

Datasets must be in the format of the [CSTR VCTK + DEMAND](https://datashare.ed.ac.uk/handle/10283/2791) dataset, also called Valentini: clean and noisy speech files in separate folders, with the same number of files, corresponding files in the same order (ideally with the same filenames), and separate folders for the training and test sets.

```text
Valentini/
   clean_trainset_56spk_wav/     # or clean_trainset_28spk_wav/
   noisy_trainset_56spk_wav/     # or noisy_trainset_28spk_wav/
   clean_testset_wav/
   noisy_testset_wav/
```

Download the dataset from [https://datashare.ed.ac.uk/handle/10283/2791](https://datashare.ed.ac.uk/handle/10283/2791) and extract it to a folder of your choice. In the example configurations, set `dataset.root_folder` to this folder (the examples use `/local/datasets/Valentini`), and `dataset.n_speakers` to `28` or `56` to select the training set.

`num_validation_samples` (default `100`) samples of the training set are used for validation. The test set is used for evaluation. In the Valentini dataset, the noisy test clips have a slightly higher SNR than the training clips, so test metrics are better than validation metrics.

For your own dataset, set `dataset_name: custom` and the `clean_train_files_path`, `noisy_train_files_path`, `clean_test_files_path`, and `noisy_test_files_path` attributes; see the [Datasets guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/speech_enhancement_docs/datasets.md).

## 1. Train a model

Edit these keys in [config_file_examples/training_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/training_config.yaml):

```yaml
model:
  model_name: stft_tcnn_medium_sigmoid
  input_shape: (1,257)

dataset:
  dataset_name: valentini
  root_folder: /path/to/Valentini
  n_speakers: 56

training:
  device: cuda:0                            # or cpu
  epochs: 100
```

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```

The model that obtained the best `training.reference_metric` (PESQ in the example) on the validation set is saved as `experiment_outputs/<date_time>/saved_models/best_trained_model.onnx`, and its weights as a `.pth` state dict in the same folder. To start training from existing weights, set `model.model_path` to a `.pt`, `.pth`, or `.pth.tar` checkpoint. On Windows, if training crashes, set `training.num_dataloader_workers` to `0`.

More options, such as model architectures, losses, regularization, resuming a training, and custom models, are described in the [Training guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/speech_enhancement_docs/training.md).

## 2. Evaluate a model

You can evaluate a pretrained model from the ST Edge AI Model Explorer by name, or your own model file with `model.model_path`. Keep `preprocessing` identical to the one used for training.

[config_file_examples/evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/evaluation_config.yaml) evaluates the quantized pretrained `stft_tcnn_medium_sigmoid` Valentini model. Set `dataset.root_folder` to your Valentini dataset and run it. Use `model_precision: float32` to evaluate the float version. Pretrained models are looked up with `dataset_name`; if you evaluate them on a custom dataset, also set `model.pretrained_dataset_name: valentini`.

To evaluate your own model, add `model_path` to the `model` section. It takes precedence over `model_name` for ONNX files:

```yaml
model:
  model_path: /path/to/experiment_outputs/<date_time>/saved_models/best_trained_model.onnx   # or quantized_model_int8.onnx
```

To evaluate a PyTorch checkpoint (`.pt`, `.pth`, or `.pth.tar`), set `model_path` to the checkpoint and keep the `model_name` and `model_specific` attributes used for training.

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name evaluation_config.yaml
```

The average PESQ, STOI, MSE, SNR, and SI-SNR on the test set are written to `stm32ai_main.log` and to `experiment_outputs/<date_time>/eval_logs/metrics_dict.json`, and the metrics of each clip to `detailed_metrics.csv`. Evaluate models with a dynamic input shape: with a static input shape, clips are trimmed or padded to the sequence length set in `evaluation.fixed_sequence_length`, which can skew the results. See the [Evaluation guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/speech_enhancement_docs/evaluation.md).

## 3. Quantize a model

Quantization uses ONNX Runtime post-training static quantization and needs calibration audio files that are representative of your data and preprocessed the same way as for training. Only float ONNX models with a dynamic input shape (batch, n_fft // 2 + 1, seq_len) can be quantized.

[config_file_examples/quantization_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/speech_enhancement/config_file_examples/quantization_config.yaml) quantizes the float pretrained `stft_tcnn_medium_sigmoid` model. By default, `quantization.num_quantization_samples` (`100` in the example) noisy files of the training set are used for calibration; set `quantization.noisy_quantization_files_path` to use other files. To quantize your own model, add:

```yaml
model:
  model_path: /path/to/experiment_outputs/<date_time>/saved_models/best_trained_model.onnx
```

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name quantization_config.yaml
```

Two int8 QDQ models are saved to `experiment_outputs/<date_time>/saved_models/`:

- `quantized_model_int8.onnx` has a dynamic input shape. Use it for evaluation.
- `quantized_model_int8_static.onnx` has the static input shape (1, n_fft // 2 + 1, `quantization.static_sequence_length`). Use it for benchmarking and deployment. A copy is also saved to `quantized_models/`.

For deployment, `static_sequence_length` must be equal to `deployment.frames_per_patch + 2 * deployment.lookahead_frames` (`40` = 30 + 2 × 5 in the examples). More options are described in the [Quantization guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/speech_enhancement_docs/quantization.md).

## 4. Run several steps at once

Chained services run consecutive steps with a single configuration file. For example, `chain_tqe` trains a model, evaluates it, quantizes it, and evaluates the quantized model:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tqe_config.yaml
```

`chain_eqe` evaluates a float model, quantizes it, and evaluates the quantized model, so you can compare their metrics in one run. The metrics of the float and quantized models are saved in `eval_logs/` and `eval_logs_quantized/`.

## Operation modes

The `operation_mode` attribute defines the service you want to run. In the names of chained modes, `t` = training, `e` = evaluation, `q` = quantization, `b` = benchmarking, `d` = deployment.

| operation_mode attribute | Operations |
|:-------------------------|:-----------|
| `training`               | Train a speech enhancement model, using an architecture provided in the zoo, or your own custom architecture |
| `evaluation`             | Evaluate a float or a quantized speech enhancement model on the test set |
| `quantization`           | Quantize a float model |
| `benchmarking`           | Benchmark a float or quantized model on an STM32 board |
| `deployment`             | Deploy a model on an STM32 board |
| `chain_tqeb`             | Sequentially: training, evaluation of trained model, quantization of trained model, evaluation of quantized model, benchmarking of quantized model |
| `chain_tqe`              | Sequentially: training, evaluation of trained model, quantization of trained model, evaluation of quantized model |
| `chain_eqe`              | Sequentially: evaluation of a float model,  quantization, evaluation of the quantized model |
| `chain_qb`               | Sequentially: quantization of a float model, benchmarking of quantized model |
| `chain_eqeb`             | Sequentially: evaluation of a float model,  quantization, evaluation of quantized model, benchmarking of quantized model |
| `chain_qd`               | Sequentially: quantization of a float model, deployment of quantized model |

See the [Benchmarking](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/speech_enhancement_docs/benchmarking.md) and [Deployment](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/speech_enhancement_docs/deployment.md) guides for the other services. Speech enhancement models can be deployed on the STM32N6570-DK board.


```{toctree}
:maxdepth: 1

Models <speech_enhancement/models>
Datasets <speech_enhancement/datasets>
Training <speech_enhancement/training>
Evaluation <speech_enhancement/evaluation>
Quantization <speech_enhancement/quantization>
Benchmarking <speech_enhancement/benchmarking>
Deployment <speech_enhancement/deployment>
```
