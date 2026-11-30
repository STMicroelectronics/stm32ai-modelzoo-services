# Arc Fault Detection (AFD) STM32 model evaluation

This document explains how to evaluate a pretrained AFD model using the evaluation service. The service computes performance metrics for a given model on a specified dataset split (typically a test set) and prints the results in the terminal and log files.

By default, evaluation runs on the host machine. Setting `evaluation.target` to `stedgeai_host` or `stedgeai_h7p` lets you evaluate a quantized model on an emulated or real STM32H7P target instead; see the [AFD STM32H7P evaluation tutorial](../tutorials/how_to_evaluate_afd_model_on_stm32h7p_target.md).

## 1. Configure the YAML file

To evaluate a pretrained AFD model, you can either edit the main [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/user_config.yaml) file or use the minimal configuration provided in [evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/evaluation_config.yaml).

The example below illustrates how to configure evaluation for a reference AFD model trained on the afd_test_bench dataset.

### 1.1 Set the model and the operation mode

First, set `model_name` + `pretrained_dataset_name` (defaults to `dataset.dataset_name`) + `input_shape` + `model_precision` to load a pretrained model by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models). To evaluate your own model, set `model_path: <path-to-your-model>` instead, pointing to a local `.keras`, `.h5`, `.tflite`, or `.onnx` file; `input_shape` is then inferred from the file. `model_name` and `model_path` are mutually exclusive: set only one. Then select the evaluation service with `operation_mode`:

```yaml
model:
  model_name: st_conv_freq
  input_shape: (4,512,1)   # (n_channels, seq_len, 1)
  model_precision: float32

operation_mode: evaluation

```

In this configuration, the frequency-domain AFD model trained on the afd_test_bench dataset is loaded from the ST Edge AI Model Explorer for evaluation. The `input_shape` must be consistent with the setting used during training.

### 1.2 Prepare the dataset

Information about the dataset used for evaluation is provided in the `dataset` section of the YAML file.

```yaml
dataset:
  dataset_name: afd_test_bench  # AFD dataset name
  class_names: [normal,arc]
  training_path: ./datasets/afd_test_bench/Arc_and_Normal_train.csv
  validation_path: 
  test_path: ./datasets/afd_test_bench/Arc_and_Normal_test.csv
  quantization_path:
  prediction_path: 
  test_split:
  validation_split: 
  quantization_split:
  to_cache: True  # Optional, use it to cache the dataset in memory for faster access
  seed: 123

```

When evaluating a pretrained model, you typically point `dataset.test_path` to a dedicated CSV file containing the test set.

- If `dataset.test_path` is set, evaluation runs on that file.
- If `dataset.test_path` is not set, provide `dataset.validation_path`; standalone evaluation requires at least one of these paths.

For reproducibility, we recommend using an explicit test CSV file (as in the example above) and keeping the same dataset configuration between training and evaluation.

### 1.3 Apply preprocessing

The dataset must be preprocessed exactly as during training. For the frequency-domain model in this example, the preprocessing section is:

```yaml
preprocessing:
  downsampling: False
  normalization: True
  time_domain: False
```

- `downsampling`: if `False`, the original sampling rate is preserved (provided that it is compatible with the model input length after FFT-based processing in the above example).
- `normalization`: if `True`, normalization parameters estimated on the training set are applied to the evaluation data.
- `time_domain`: if `False`, the pipeline computes frequency-domain features (FFT magnitude).

Preprocessing parameters must match those used when training and (if applicable) quantizing the model.

**Note:** For FFT-based preprocessing, the test window length must be at least `2 × input_shape[1]`, since the FFT spectrum is symmetric and only the positive half is retained.

## 2. Evaluate your model

If you chose to modify the [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/user_config.yaml), you can evaluate the model by running the following command from the AFD folder:

```bash
python stm32ai_main.py 
```
If you chose to update the [evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/evaluation_config.yaml) and use it, then run the following command from the AFD folder:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name evaluation_config.yaml
```

## 3. Visualize the evaluation results

The accuracy is printed in the terminal and the confusion matrix is displayed. The confusion matrix is stored in  **experiments_outputs/\<date-and-time\>**. Below is an example of the confusion matrix displayed after running the evaluation service.

![plot](../img/afd_float_model_confusion_matrix_test_set.png)

You can also find the evaluation results saved in the log file **stm32ai_main.log** under **experiments_outputs/\<date-and-time\>**.

You can also visualize the results using MLflow. From `experiments_outputs/`, run `mlflow ui` and open the provided link in your browser.
