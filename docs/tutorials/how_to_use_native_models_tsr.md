# How to Use tsai Native Models

This tutorial lists every supported model, explains which parameters you can
customize, describes multi-target compatibility, and shows how to resume from
or evaluate an existing model file.

---

## 1. Supported models at a glance

Model names are **case-insensitive**. See the [models guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_regression_docs/models.md) for the current registered names, including recurrent models, zoo variants, and custom examples.

---

## 2. Multi-target compatibility

Set your target array to shape `(N, n_targets)`. The trainer detects multiple
targets and configures the model output accordingly. Verify training and export
for your selected architecture and target.

### Output range

Check the selected architecture and its output-range settings before assuming
that it can predict a particular range, such as negative values.

### Recommendation

| Use case | Model |
|---|---|
| General baseline | `fcnplus` |
| Larger Inception baseline | `inceptiontimeplus` |
| Lightweight / embedded | `fcnplus` with `layers: [64, 128, 64]` |
| Very deep | `xresnet1d50plus` |

### Recommendation for multi-target

| Use case | Recommended model |
|---|---|
| General multi-target baseline | `fcnplus` |
| Larger multi-target baseline | `inceptiontimeplus` or `inceptiontimexlplus` |
| Deepest / largest model | `xresnet1d50plus` or `xresnet1d101plus` |
| Lightweight embedded target | `fcnplus` with small `layers: [64, 128, 64]` |

## 3. Using a model — basic config

Specify `model_name` and, optionally, `arch_params` to override defaults:

```yaml
model:
  model_name: fcnplus    # case-insensitive
```

---

## 4. Customizing architecture parameters (`arch_params`)

Every model has a set of **default architecture parameters** shown in the table
below.  You can override any subset of them via `model.arch_params` in your
config.  Parameters you do not specify keep their default values.

```yaml
model:
  model_name: fcnplus
  arch_params:
    layers: [64, 128, 64]     # override default [128, 256, 128]
    fc_dropout: 0.3           # add regularization dropout
    separable: true           # use depthwise-separable convolutions
```

### Selected default parameters

The examples below cover common architectures. For all registered defaults,
including recurrent models and zoo variants, consult the
[model registry](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/tsai_adapter/src/models/models.py).
Each `arch_params` fragment belongs under the `model` section, as in the
example above.

#### `mlp`
```yaml
arch_params:
  layers: [500, 500, 500]   # hidden layer sizes
  ps: [0.1, 0.2, 0.2]       # dropout probabilities per layer
  fc_dropout: 0.0           # final fully-connected dropout
  use_bn: false             # batch normalization in hidden layers
  bn_final: false           # batch normalization before final layer
  lin_first: false          # put linear layer before activation
```

#### `gmlp`
```yaml
arch_params:
  patch_size: 1     # input patch size along time axis
  d_model: 256      # gating model dimension
  d_ffn: 512        # feed-forward network dimension
  depth: 6          # number of gMLP blocks
```

#### `fcn`
```yaml
arch_params:
  layers: [128, 256, 128]   # conv filter counts per block
  kss: [7, 5, 3]            # kernel sizes per block
```

#### `fcnplus`
```yaml
arch_params:
  layers: [128, 256, 128]   # conv filter counts
  kss: [7, 5, 3]            # kernel sizes
  coord: false              # add coordinate channels (CoordConv)
  separable: false          # use depthwise-separable convolutions
  use_bn: false             # batch normalization
  fc_dropout: 0.0           # dropout before the output head
  zero_norm: false          # zero-initialize batch norm weights
  residual: false           # add residual connections
```

#### `rescnn`
```yaml
arch_params:
  coord: false
  separable: false
  zero_norm: false
```

#### `resnetplus`
```yaml
arch_params:
  nf: 64                  # base number of filters
  sa: false               # self-attention in the final block
  se: null                # squeeze-excitation ratio (null = disabled)
  fc_dropout: 0.0
  concat_pool: false
  flatten: false
  ks: [7, 5, 3]           # kernel sizes
  coord: false
  separable: false
  bn_1st: true
  zero_norm: false
```

#### `omniscalecnn`
```yaml
arch_params:
  layers: [1024, 229376]   # channel sizes per stage
```

#### `inceptiontime`
```yaml
arch_params:
  nf: 32          # number of filters in each inception block
  ks: 40          # max kernel size
  bottleneck: true
  residual: true
  depth: 6        # number of inception blocks
```

#### `inceptiontimeplus`
```yaml
arch_params:
  nf: 32
  ks: 40
  bottleneck: true
  padding: same
  coord: false
  separable: false
  dilation: 1
  stride: 1
  conv_dropout: 0.0    # dropout inside inception blocks
  sa: false            # self-attention
  norm: Batch          # normalization type: "Batch" | "Layer" | "Instance"
  zero_norm: false
  bn_1st: true
  residual: true
  depth: 6
```

#### `inceptiontimexlplus`
```yaml
arch_params:
  nf: 64
  ks: 40
  depth: 12         # deeper than the standard InceptionTimePlus
  bottleneck: true
  conv_dropout: 0.0
  separable: false
  sa: false
  norm: Batch
  zero_norm: false
  bn_1st: true
  residual: true
```

#### `multiinceptiontimeplus`
```yaml
arch_params:
  nf: 32
  depth: 6
  stoch_depth: 1.0    # stochastic depth probability (1.0 = all blocks kept)
  flatten: false
  concat_pool: false
  fc_dropout: 0.0
  bn: false
```

#### `xceptiontimeplus`
```yaml
arch_params:
  nf: 16
  coord: false
  norm: Batch
  concat_pool: false
  adaptive_size: 50   # adaptive average pooling output size
```

#### `tcn`
```yaml
arch_params:
  layers: [25, 25, 25, 25, 25, 25, 25, 25]   # 8 layers, 25 filters each
  ks: 7              # kernel size (same for all layers)
  conv_dropout: 0.0
  fc_dropout: 0.0
```

#### `tst` (Time Series Transformer)
```yaml
arch_params:
  d_model: 128     # embedding dimension
  n_heads: 8       # attention heads (must divide d_model evenly)
  d_ff: 256        # feed-forward inner dimension
  n_layers: 3      # transformer encoder layers
  dropout: 0.1     # attention dropout
  fc_dropout: 0.1  # head dropout
```

#### `lstm_fcn`
```yaml
arch_params:
  hidden_size: 128
  rnn_layers: 2
  fc_dropout: 0.1
  rnn_dropout: 0.5
```

#### `xcm`
```yaml
arch_params:
  nf: 64
  fc_dropout: 0.1
  bn: true
```

#### `xresnet1dplus` (configurable ResNet)
```yaml
arch_params:
  expansion: 4               # bottleneck expansion factor
  layers: [3, 4, 6, 3]       # residual blocks per stage (ResNet-50 layout)
  fc_dropout: 0.0
  stem_szs: [32, 32, 64]     # stem convolution channel sizes
  widen: 1.0                 # channel width multiplier
  sa: false
  ks: 3
  stride: 2
  coord: false
```

#### `simplecnn1d` (custom example)
```yaml
arch_params:
  nf: 64          # convolutional filters per block
  ks: 7           # kernel size (odd numbers recommended)
  depth: 3        # number of Conv1d → BN → ReLU blocks
  fc_dropout: 0.0 # dropout before the linear head
```

#### Preset XResNet1d variants
`xresnet1d18`, `xresnet1d34`, `xresnet1d50`, `xresnet1d101`, `xresnet1d152` and
their `*plus` counterparts select preset architectures. Overrides must be
accepted by the selected tsai constructor; consult the registry and constructor
before setting `arch_params`.

---

## 5. Choosing the right model

### Recommended configuration — FloodModeling1

**`fcnplus`** with `residual=True` is the recommended model for time series regression.
It achieves **R² = 0.903** on FloodModeling1 (673 samples, 1 channel, 266 timesteps).

| Model | Params | MAE (std.) | RMSE (std.) | R² |
|---|---|---|---|---|
| `fcnplus` (`residual=True`, layers=[128,256,128]) | 265 K | 0.0042 | 0.0059 | **0.903** |

Full reproducible configuration:

```yaml
general:
  project_name: time_series_regression
  global_seed: 42
  deterministic_ops: True

model:
  model_name: fcnplus
  arch_params:
    layers: [128, 256, 128]
    kss: [7, 5, 3]
    fc_dropout: 0.1
    residual: true

operation_mode: training

dataset:
  dataset_name: FloodModeling1

preprocessing:
  standardization: true

training:
  batch_size: 32
  epochs: 200
  optimizer:
    Adam:
      learning_rate: 0.001
      weight_decay: 1.0e-4
  early_stopping:
    patience: 40
```

The `residual=True` skip connection improves gradient flow and is particularly
beneficial on small datasets. This is consistent with the **Monash Time Series
Regression Archive** paper (Tan et al., 2020), which identifies FCN-type architectures
as top performers for small to medium-size regression datasets.

**Training curves** (stable convergence, best checkpoint at epoch 155 out of 200):

![FCNPlus training curves](../img/tsr_fcnplus_floodmodeling1_training.png)

**Predictions vs targets** (validation set, R² = 0.903):

![FCNPlus scatter](../img/tsr_fcnplus_floodmodeling1_scatter.png)

---

### Model selection guidelines

### Default — single or multi-target, any dataset size
```yaml
model:
  model_name: fcnplus
  arch_params:
    layers: [128, 256, 128]
    kss: [7, 5, 3]
    fc_dropout: 0.1
    residual: true
```
`fcnplus` is the recommended starting point: fast to train, strong accuracy, supports
multi-target, and exports to compact ONNX models (RAM ≈ 79 KiB after 8-bit
quantization for FloodModeling1).

### For longer sequences (> 500 timesteps)
`inceptiontimexlplus` handles long-range dependencies better than standard FCN
variants thanks to its deeper inception stack (`depth=12`).

### For multi-channel inputs (e.g., `HouseholdPowerConsumption`, `LiveFuelMoistureContent`)
`inceptiontimeplus`, `resnetplus`, or `xresnet1d50plus` — the multi-filter
inception blocks capture cross-channel patterns well.

### For single-target only (more model choices)
If you don't need multi-target, you can also use: `mlp`, `gmlp`, `fcn`,
`rescnn`, `resnet`, `inceptiontime`, `tcn`, `tst`, `lstm_fcn`, and the
non-Plus `xresnet1d*` variants.

### For embedded targets (RAM / Flash constrained)
Prefer smaller models: `fcnplus` with reduced `layers`, or `resnetplus` with
small `nf`.

---

## 6. Starting from an existing model

### 6.1 Resuming training from a saved tsai learner (`.pkl`)

If a previous training run was interrupted or you want to fine-tune, provide
the path to the saved `Learner` export:

```yaml
model:
  model_path: ./experiments_outputs/<timestamp>/saved_models/fcnplus_tsai_monash_1x1x266_float32.pkl

operation_mode: training    # or any chain that includes training
```

The trainer loads the learner and its weights, replaces its dataloaders with
the configured dataset, and continues training. Remove `model_name` when
setting `model_path`; the two keys are mutually exclusive.

### 6.2 Evaluating or predicting with an existing ONNX model

For `evaluation`, `quantization`, `prediction`, and `benchmarking`, point
`model_path` to an ONNX file. Quantization and chains that quantize require a
float model:

```yaml
model:
  model_path: ./experiments_outputs/<timestamp>/saved_models/fcnplus_tsai_monash_1x1x266_float32.onnx

operation_mode: evaluation   # or quantization / prediction / benchmarking
```

The pipeline infers the framework from the file extension:
- `.onnx` → ONNX Runtime evaluator / quantizer / predictor
- `.pkl`  → tsai native learner evaluator / predictor

### 6.3 File extension rules

| Extension | Modes supported | Notes |
|---|---|---|
| `.onnx` | `evaluation`, `quantization`, `prediction`, `benchmarking`, `chain_qb`, `chain_eqeb`, `chain_eqe` | Quantization modes require a float ONNX model |
| `.pkl` | `training`, `evaluation`, `prediction`, `chain_tb`, `chain_tqe`, `chain_tbqeb` | tsai Learner export; training chains export ONNX before quantization or benchmarking |

---

## 7. Typical training configs with arch customization

### FCNPlus — best config for FloodModeling1 (R² = 0.903)

```yaml
general:
  project_name: time_series_regression
  global_seed: 42
  deterministic_ops: True

model:
  model_name: fcnplus
  arch_params:
    layers: [128, 256, 128]
    kss: [7, 5, 3]
    fc_dropout: 0.1
    residual: true

operation_mode: training

dataset:
  dataset_name: FloodModeling1

preprocessing:
  apply_fft: false
  standardization: true

training:
  batch_size: 32
  epochs: 200
  optimizer:
    Adam:
      learning_rate: 0.001
      weight_decay: 1.0e-4
  early_stopping:
    patience: 40

mlflow:
  uri: ./experiments_outputs/mlruns

hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

### InceptionTimePlus — best config for FloodModeling1

Multi-scale temporal convolutions and optional self-attention make `inceptiontimeplus`
a strong alternative when the dataset has longer or more complex temporal patterns.

```yaml
general:
  project_name: time_series_regression
  logs_dir: logs
  saved_models_dir: saved_models
  display_figures: True
  global_seed: 42
  deterministic_ops: True

model:
  model_name: inceptiontimeplus
  arch_params:
    nf: 64          # more filters than the default (32) → richer feature space
    depth: 9        # deeper than the default (6) → richer temporal hierarchy
    ks: 40          # large kernel: captures both short and long flood dynamics
    bottleneck: true
    padding: same
    sa: true        # self-attention at the final block → locates flood peaks
    conv_dropout: 0.05
    residual: true
    norm: Batch
    bn_1st: true
    zero_norm: false

operation_mode: training

dataset:
  dataset_name: FloodModeling1

preprocessing:
  apply_fft: false
  standardization: true

training:
  batch_size: 32
  epochs: 200
  optimizer:
    Adam:
      learning_rate: 0.001
      weight_decay: 1.0e-4
  early_stopping:
    patience: 40

mlflow:
  uri: ./experiments_outputs/mlruns

hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

---

## 8. Multi-target regression example end-to-end

```yaml
# 4-output regression on a custom NPZ dataset
model:
  model_name: fcnplus
  arch_params:
    layers: [64, 128, 64]
    fc_dropout: 0.2

operation_mode: chain_tqe    # train → quantize → evaluate

dataset:
  dataset_name: my_4target_dataset
  training_path:   ./datasets/my_dataset/train.npz    # y shape: (N, 4)
  validation_path: ./datasets/my_dataset/val.npz
  test_path:       ./datasets/my_dataset/test.npz

preprocessing:
  apply_fft: false
  standardization: true

training:
  batch_size: 64
  epochs: 80
  optimizer:
    Adam:
      learning_rate: 0.001
  early_stopping:
    patience: 15

quantization:
  quantizer: Onnx_quantizer
  quantization_type: PTQ
  granularity: per_channel
  target_opset: 21
  export_dir: quantized_models
  onnx_quant_parameters:
    weightType: Int8
    activType: Int8
    AdaQuant: False
    Qmn: False
  onnx_extra_options:
    WeightSymmetric: true
    ActivationSymmetric: false
    QuantizeBias: true

mlflow:
  uri: ./experiments_outputs/mlruns

hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

The pipeline will automatically detect 4 outputs, print per-target metrics
(MAE, RMSE, R² for each of the 4 outputs), and save 4 separate scatter plots.

For information on datasets and data formats, see the [dataset guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_regression_docs/datasets.md).

---

## 9. Where trained models are saved

After training, the pipeline saves artifacts under the Hydra output directory:

```text
experiments_outputs/<timestamp>/
├── saved_models/
│   ├── .../models/<stem>.pth        ← best checkpoint when early stopping is enabled
│   ├── <stem>.pkl                   ← trainable tsai Learner
│   └── <stem>.onnx                  ← ONNX export for evaluation, quantization, or benchmarking
├── Training_curves.png           ← loss curves per epoch
├── Predictions_vs_Targets.png    ← scatter plot (single-target)
├── Predictions_vs_Targets_output_<n>.png  ← per-target scatter (multi-target)
├── stm32ai_main.log              ← full run log with all metrics
└── .hydra/
    └── config.yaml               ← resolved config for reproducibility
```

For training, `<stem>` includes the internal dataset-loader key, such as `tsai_npz` or `tsai_monash`, rather than the configured dataset name. It does not encode the number of targets. Keep runs separate when the same model and input shape are used with different datasets.

Use the `.onnx` path as `model_path` for subsequent `quantization`,
`benchmarking`, or `evaluation` runs.  Use the `.pkl` path to resume or
fine-tune training.
