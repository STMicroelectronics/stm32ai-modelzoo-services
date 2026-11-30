# Arc Fault Detection STM32 model zoo

Arc Fault Detection (AFD) classifies electrical waveforms as normal or arc events. This page introduces the TensorFlow workflow for preparing data, training, evaluating, quantizing, and benchmarking an AFD model.

## Before you start

1. Set up the Python environment described in [Getting started](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/getting_started.md).
2. Run the commands below from the `arc_fault_detection` directory:

   ```bash
   cd arc_fault_detection
   ```

3. Start with the [example configurations](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/arc_fault_detection/config_file_examples) or the full [user configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/user_config.yaml).
4. Pretrained models are loaded by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models). For example:

   ```yaml
   model:
     model_name: st_conv_freq
     input_shape: (4, 512, 1)
     pretrained_dataset_name: afd_test_bench
     model_precision: w8a8_ptq
   ```

   To use your own model file instead, replace these four attributes with `model_path: <path-to-your-model>`. `model_name` and `model_path` are mutually exclusive.

### How a run works

Select a service with `operation_mode` and run:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name <config-file>.yaml
```

Without these options, the script uses `user_config.yaml`. Hydra creates an experiment directory under `experiments_outputs/<timestamp>/` by default, containing the resolved configuration, `stm32ai_main.log`, and the applicable model and result artifacts. Configuration values can also be overridden on the command line.

## Prepare your dataset

Use headerless CSV files with one waveform per row and a final integer class label (`0` for normal, `1` for arc) for training, validation, testing, and calibration. Prediction CSVs contain waveform columns only. Set `dataset.dataset_name: afd_test_bench`, including for your own data, and provide matching `class_names`.

The reference configuration points to CSVs in `datasets/afd_test_bench/`. If they are not extracted, the loader can extract them from the adjacent `datasets/afd_test_bench.zip`. See the [dataset guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/arc_fault_detection_docs/datasets.md) and [dataset preparation tutorial](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/tutorials/how_to_prepare_my_own_afd_dataset.md) for waveform length, grouping, and split requirements.

## 1. Train a model

Start from [training_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/training_config.yaml). Set the training, validation, and test CSV paths and use preprocessing consistent with the model's input shape. The example trains from randomly initialized weights; to warm-start from a compatible `.keras` or `.h5` checkpoint, set `training.initialize_parameters_from` to its path.

```yaml
model:
  model_name: st_conv_time
  input_shape: (1, 512, 1)

preprocessing:
  downsampling: true
  normalization: true
  time_domain: true
```

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml
```

The trained Keras models are saved in the run's `saved_models/` directory. See the [training guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/arc_fault_detection_docs/training.md) for configuration and checkpoint options.

## 2. Evaluate a model

Start from [evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/evaluation_config.yaml), set `dataset.test_path` or `dataset.validation_path`, and keep the training preprocessing. When normalization is enabled, also provide the original `training_path` for its statistics. To evaluate your own model, replace the example's `model` section with `model_path: /path/to/model.keras` or a supported quantized model.

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name evaluation_config.yaml
```

Accuracy and confusion matrices are recorded in the experiment output. The [evaluation guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/arc_fault_detection_docs/evaluation.md) also describes evaluation on a supported STM32H7P target.

## 3. Quantize a model

Start from [quantization_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/quantization_config.yaml). Select a float model, provide representative calibration waveforms, and retain the preprocessing used for training. `TFlite_converter` produces a quantized TFLite model; `Onnx_quantizer` produces an ONNX model.

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name quantization_config.yaml
```

The result is written under the run's `quantized_models/` directory. Compare it with the float model using the [quantization-accuracy tutorial](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/tutorials/how_to_compare_the_accuracy_after_quantization_of_my_model_afd.md).

## 4. Run several steps at once

Chained modes pass the model between consecutive services. For example, `chain_tqe` trains, quantizes, and evaluates:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name chain_tqe_config.yaml
```

Use an example configuration for the chosen chain and configure every included service. `chain_eqe` compares a float model with its quantized version; `chain_qb` quantizes and benchmarks.

## Operation modes

In chained mode names, `t` = training, `e` = evaluation, `q` = quantization, and `b` = benchmarking.

| `operation_mode` | Operations |
|:--|:--|
| `training` | Train a model |
| `evaluation` | Evaluate a float or quantized model |
| `quantization` | Quantize a float model |
| `benchmarking` | Measure model footprints and, where available, target performance |
| `prediction` | Predict classes for new waveforms |
| `chain_tb` | Train and benchmark |
| `chain_tbqeb` | Train, benchmark, quantize, evaluate, and benchmark |
| `chain_tqe` | Train, quantize, and evaluate |
| `chain_eqe` | Evaluate float, quantize, and evaluate quantized |
| `chain_qb` | Quantize and benchmark |
| `chain_eqeb` | Evaluate float, quantize, evaluate quantized, and benchmark |

See the [benchmarking](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/arc_fault_detection_docs/benchmarking.md) and [prediction](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/arc_fault_detection_docs/prediction.md) guides for the remaining standalone services. This use case does not implement a `deployment` operation mode; benchmarking and on-target evaluation are not automated application deployment.

```{toctree}
:maxdepth: 1

Models <arc_fault_detection/models>
Training <arc_fault_detection/training>
Evaluation <arc_fault_detection/evaluation>
Quantization <arc_fault_detection/quantization>
Benchmarking <arc_fault_detection/benchmarking>
Prediction <arc_fault_detection/prediction>
Datasets <arc_fault_detection/datasets>
```
