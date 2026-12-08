# Gaze Estimation STM32 model evaluation

Our evaluation service is a comprehensive tool that enables users to assess the accuracy of their ONNX (float or QDQ) gaze estimation models. By uploading their model and a validation set, users can quickly and easily evaluate the performance of their model and generate various metrics, such as **mean angular error in degrees**, for which lower values are better.

The evaluation service is designed to be fast, efficient, and accurate, making it an essential tool for anyone looking to evaluate the performance of their gaze estimation model.

## 1. Configure the YAML file

To use this service and achieve your goals, you can use the [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/gaze_estimation/user_config_pt.yaml) or directly update the [evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/gaze_estimation/config_file_examples_pt/evaluation_config.yaml) file and use it. This file provides an example of how to configure the evaluation service to meet your specific needs.

Alternatively, you can follow the tutorial below, which shows how to evaluate your pre-trained gaze estimation model using our evaluation service.

### 1.1 Set the model and operation mode

As mentioned previously, all the sections of the YAML file must be set in accordance with this **[evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/gaze_estimation/config_file_examples_pt/evaluation_config.yaml)**.
In particular, `operation_mode` should be set to evaluation and the `evaluation` section should be filled as in the following example: 

```yaml
operation_mode: evaluation

model:
  framework: torch
  model_name: st_resnetmicro_actrelu_pt
  input_shape: [3, 224, 224]
  model_precision: float32
  pretrained_dataset_name: ethxgaze

```

Use an exported float or QDQ model with a float32 image input and a single `[pitch, yaw]` output in radians.

### 1.2 Prepare the evaluation dataset

Information about the dataset you want to use for evaluation is provided in the `dataset` section of the configuration file, as shown in the YAML code below.

```yaml
dataset:
  dataset_name: ethxgaze
  data_dir: <data-dir-root-directory> #Path to the directory containing the train, val and test/test_person_specific directories
  test_split: test #Supports also test_person_specific option
  reference_path: <Path-to-the-ETH-XGAZE-directory> #Path to the ETH-XGaze directory containing the test/test_person_specific labels
  workers: 8
  pin_mem: false
```

`data_dir` is the root containing the HDF5 split folders. `test_split` accepts `val`, `test`, and `test_person_specific`. `val` uses embedded labels; the two official test splits require `reference_path` pointing to the official ETH-XGaze repository root. See [datasets](datasets.md#3-configure-evaluation-data) for reference formats and ordering requirements.

### 1.3 Apply preprocessing and select the target

The images from the dataset need to be preprocessed before they are presented to the network for evaluation.
This includes rescaling and resizing. In particular, they need to be rescaled exactly as they were at the training step.
This is illustrated in the YAML code below:

```yaml
preprocessing:
  rescaling: {scale: 1/255, offset: 0}
  color_mode: rgb
  normalization:
    mean: [0.485, 0.456, 0.406]
    std: [0.229, 0.224, 0.225]

evaluation:
  target: host
  input_type: float32
  output_type: float32
  input_chpos: chfirst
  output_chpos: chlast
  max_samples: null
```

In this example, the pixels of the input images read in the dataset are in the interval [0, 255], that is UINT8. If you set `scale` to 1./255 and `offset` to 0, they will be rescaled to the interval [0.0, 1.0]. 
If you set `scale` to 1/127.5 and `offset` to -1, they will be rescaled to the interval [-1.0, 1.0].

The `color_mode` attribute must be one of "*grayscale*", "*rgb*" or "*rgba*".

Preprocessing must match training; see [preprocessing details](datasets.md#5-apply-preprocessing). Supported targets are:

| Target | Inference |
| --- | --- |
| `host` | ONNX Runtime on the host. |
| `stedgeai_host` | ST Edge AI generated model on the host. |
| `stedgeai_n6` | ST Edge AI model-validation execution on an N6 target. |
| `stedgeai_h7p` | ST Edge AI model-validation execution on an H7P target. |

Non-host targets require `tools.stedgeai`, a complete local ST Edge AI installation, and `on_cloud: false`. Set `path_to_stedgeai` to the executable on your system. Device targets additionally require the corresponding `n6_loader.py` or `h7p_loader.py` supplied with that installation and the appropriate connected hardware. Select a target supported by your model and tool version.

The gaze batches are NCHW. `input_chpos: chfirst` selects this layout for non-host inference; `chlast` requests conversion to NHWC before AI Runner invocation. Keep external input/output types float32 for QDQ models as well as float models.

`max_samples` can be a positive integer for a short check. Null evaluates the entire selected loader. A cap processes the first samples in loader order, not a random subset, and may cover only the first subject. Do not report such a run as full-dataset performance metric.

Host evaluation accommodates the ONNX model's batch dimension, padding the final batch of a static-batch model and excluding padding from metrics. Non-host targets are invoked one image at a time.

### 1.4 Hydra and MLflow settings

The `mlflow` and `hydra` sections must always be present in the YAML configuration file. The `hydra` section can be used to specify the name of the directory where experiment directories are saved and/or the pattern used to name experiment directories. With the YAML code below, every time you run any service, an experiment directory is created that contains all the directories and files created during the run. The names of experiment directories are all unique as they are based on the date and time of the run.

```yaml
hydra:
   run:
      dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

The `mlflow` section is used to specify the location and name of the directory where MLflow files are saved, as shown below:

```yaml
mlflow:
   uri: ./experiments_outputs/mlruns
```

## 2. Evaluate your model

If you chose to modify the [user_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/gaze_estimation/user_config_pt.yaml), you can evaluate the model by running the following command from the UC folder:

```bash
python stm32ai_main.py
```
If you chose to update the [evaluation_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/gaze_estimation/config_file_examples_pt/evaluation_config.yaml) and use it, then run the following command from the UC folder:

```bash
python stm32ai_main.py --config-path ./config_file_examples_pt/ --config-name evaluation_config.yaml
```

## 3. Inspect the evaluation results

The service reports:

- Mean angular error between predicted and reference unit gaze vectors, in **degrees**.
- Pitch and yaw mean absolute error (MAE), in **radians**.
- Pitch and yaw root mean squared error (RMSE), in **radians**.

Results are printed, written to the run's `stm32ai_main.log`, and logged to MLflow. Test-loader metric names use `float_ang_test_set`, `float_mae_pitch_test_set`, `float_mae_yaw_test_set`, `float_rmse_pitch_test_set`, and `float_rmse_yaw_test_set`. Quantized models use the `int_` prefix. Evaluation following standalone training uses the `validation_set` suffix instead.

The run directory contains `float_gaze_predictions_test_set.csv` or `int_gaze_predictions_test_set.csv`, with columns `subject`, `frame_index`, `cam_index`, `pred_pitch`, `pred_yaw`, `gt_pitch`, and `gt_yaw`. All CSV angles are radians. The standard service test loader does not retain subject/frame/camera metadata: it uses fallback sample indices for `subject` and `-1` for frame and camera indices. The predictions and labels remain aligned in dataset order.

Metrics are pooled over the evaluated samples. In particular, selecting person-specific reference rows does **not** compute the official person-specific mean-of-subject-scores aggregation or adapt the model to each person. The service does not generate official submission text files.


## 4. Chained services chain_eqe and chain_eqeb

If you want to run multiple steps in one launch, you can use chained services.


The **[chain_eqe](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/gaze_estimation/config_file_examples_pt/chain_eqe_config.yaml)** service runs quantization first, then evaluates the generated quantized model.

```bash
python stm32ai_main.py --config-path ./config_file_examples_pt/ --config-name chain_eqe_config.yaml
```

The **[chain_eqeb](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/gaze_estimation/config_file_examples_pt/chain_eqeb_config.yaml)** service runs quantization, evaluation, and then benchmarking in one flow.

```bash
python stm32ai_main.py --config-path ./config_file_examples_pt/ --config-name chain_eqeb_config.yaml
```

