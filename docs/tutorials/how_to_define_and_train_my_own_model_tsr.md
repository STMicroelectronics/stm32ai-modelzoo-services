# How to Add a New Model

This tutorial explains how to define a new time series regression architecture, register it in the TSR pipeline, and run a training experiment with it.

The repository ships with `SimpleCNN1dRegressor` as a worked example — see [custom_models.py](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/tsai_adapter/src/models/custom_models.py) and its entry in [models.py](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_regression/tsai_adapter/src/models/models.py).

---

## 1. Understand the model registry

All supported architectures are defined in:

```text
time_series_regression/tsai_adapter/src/models/models.py
```

This file defines two dicts, each mapping a lowercase `model_name` key to a dict with two fields:
- `"arch"` — the callable / class passed to tsai's `TSRegressor`.
- `"arch_config"` — default keyword arguments forwarded to the arch constructor.

- `_STANDARD_MODEL_SPECS` — architectures imported from the `tsai` library (Option A below).
- `_CUSTOM_MODEL_SPECS` — architectures defined in-repo, in `custom_models.py` (Option B below).

Both are merged into `_MODEL_SPECS = {**_STANDARD_MODEL_SPECS, **_CUSTOM_MODEL_SPECS}`, which is what the rest of the pipeline (config parsing, `_build_spec`) looks up by `model_name`.

Actual registration into the global `MODEL_WRAPPER_REGISTRY` (used by `get_model(cfg)`) happens on import, in two thin wrapper modules that each loop over their respective spec dict:

```text
time_series_regression/tsai_adapter/wrappers/models/standard_models/tsai_models.py   # registers _STANDARD_MODEL_SPECS
time_series_regression/tsai_adapter/wrappers/models/custom_models/custom_models.py   # registers _CUSTOM_MODEL_SPECS
```

You never need to touch these two wrapper files when adding a model — they pick up new entries in `_MODEL_SPECS` automatically.

When the user sets `model_name: my_model` in the YAML config, `_build_spec` looks up `_MODEL_SPECS`, merges any `arch_params` overrides from the config, and returns a `TsaiModelSpec`. The pipeline then infers `c_in` (number of input channels) and `c_out` (number of regression targets) from the dataset and passes them to the architecture constructor alongside the merged `arch_config` — you never set these manually.

`_SUPPORTED_MODELS` in `parse_config.py` is **derived automatically** from `_MODEL_SPECS.keys()` — you only need to update one file.

Model zoo variants (`fcnplusres`, `fcnplusres64`, `inceptiontime16`) keep their full zoo name as `model_name`. They are declared in the `_MODEL_VARIANTS` lookup table of `models.py`, which maps each name to its tsai base architecture and its `arch_config` overrides, and are added to `_STANDARD_MODEL_SPECS` automatically.

---

## 2. Option A — Register an existing tsai architecture

The [models guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_regression_docs/models.md) lists the registered architectures. In short, the `model_name` keys are:

```text
mlp  gmlp  fcn  fcnplus  fcnplusres  fcnplusres64  rescnn  resnet  resnetplus  omniscalecnn
inceptiontime  inceptiontime16  inceptiontimeplus
inceptiontimeplus17x17  inceptiontimeplus32x32  inceptiontimeplus47x47  inceptiontimeplus62x62
inceptiontimexlplus  multiinceptiontimeplus  xceptiontimeplus
tcn  tst  lstm  gru  lstmplus  gruplus  lstm_fcn  xcm  xresnet1dplus
xresnet1d{18,34,50,101,152}  xresnet1d{18,34,50,101,152}plus
simplecnn1d  deeppmsm_cnn  (custom)
```

If the model you need is already listed above, just set `model_name` in your YAML — no code changes required.

If the architecture exists in `tsai.models.*` but is not yet registered, add a spec entry:

**Step 1:** Open `time_series_regression/tsai_adapter/src/models/models.py`.

**Step 2:** Import the architecture at the top of the file (alongside the existing imports). For example, to add `GRU_FCN` (a gated-recurrent + convolutional hybrid from the same module as the already-registered `LSTM_FCN`):

```python
from tsai.models.RNN_FCN import GRU_FCN
```

**Step 3:** Add an entry to `_STANDARD_MODEL_SPECS` (not `_CUSTOM_MODEL_SPECS` — `GRU_FCN` comes from the `tsai` library, it isn't a repo-defined architecture). Insert the assignment after the dictionary is defined and before `_MODEL_SPECS` is assembled:

```python
_STANDARD_MODEL_SPECS["gru_fcn"] = {
    "arch": GRU_FCN,
    "arch_config": {
        "hidden_size": 128,
        "rnn_layers": 1,
        "fc_dropout": 0.1,
        "rnn_dropout": 0.5,
    },
}
```

The key (`"gru_fcn"`) is the `model_name` used in the YAML config (case-insensitive).

**Step 4:** The registration loop in `wrappers/models/standard_models/tsai_models.py` picks up every entry in `_STANDARD_MODEL_SPECS` automatically — no additional code is needed:

```python
for _model_name in _STANDARD_MODEL_SPECS:
    _register_model_wrapper(_model_name)
```

**Step 5:** Use your model in the YAML config:

```yaml
model:
  model_name: gru_fcn
  arch_params:
    hidden_size: 256       # override any default
    rnn_layers: 2
```

---

## 3. Option B — Register a custom architecture (new Python class)

If you are defining a brand-new architecture, place it in the dedicated custom models file:

```text
time_series_regression/tsai_adapter/src/models/custom_models.py
```

**Requirements** — your `nn.Module` must:
- Declare `c_in` (number of input channels) and `c_out` (number of regression outputs) as the **first two positional arguments** in `__init__`. You never set their values yourself — tsai reads them from the dataset (`X.shape[1]` and `y.shape[-1]`) and passes them automatically when it instantiates your class. Omitting them causes a `TypeError` at runtime.
- Accept all tunable hyperparameters as additional keyword arguments (so they can be listed in `arch_config` and overridden via `arch_params`).
- Return a tensor of shape `(batch, c_out)` from `forward(x)`.

**Example** (adapted from the registered `SimpleCNN1dRegressor` in `custom_models.py`):

```python
from torch import nn


class MyCustomModel(nn.Module):
    """Stacked 1-D CNN backbone with a linear regression head."""

    def __init__(self, c_in: int, c_out: int, nf: int = 64, ks: int = 7,
                 depth: int = 3, fc_dropout: float = 0.0):
        super().__init__()
        layers = []
        in_ch = c_in
        for _ in range(depth):
            layers += [
                nn.Conv1d(in_ch, nf, kernel_size=ks, padding=ks // 2),
                nn.BatchNorm1d(nf),
                nn.ReLU(inplace=True),
            ]
            in_ch = nf
        self.backbone = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(fc_dropout)
        self.head = nn.Linear(nf, c_out)

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        return self.head(x)
```

After writing the class, import it in `models.py` and add it to `_CUSTOM_MODEL_SPECS` after that dictionary is defined and before `_MODEL_SPECS` is assembled:

```python
from time_series_regression.tsai_adapter.src.models.custom_models import MyCustomModel

_CUSTOM_MODEL_SPECS["mycustommodel"] = {
    "arch": MyCustomModel,
    "arch_config": {
        "nf": 64,
        "fc_dropout": 0.1,
    },
}
```

The registration loop in `wrappers/models/custom_models/custom_models.py` picks up the new entry automatically — no additional code is needed.

Then use it:

```yaml
model:
  model_name: mycustommodel
  arch_params:
    nf: 128
    fc_dropout: 0.2
```

---

## 4. Run a training experiment

Use the provided `training_config.yaml` and override `model_name` on the command line:

```bash
# Quick smoke-test with the built-in SimpleCNN1d on FloodModeling1
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml \
    model.model_name=simplecnn1d training.epochs=3
```

For your own model, replace `simplecnn1d` with your registered key:

```bash
python stm32ai_main.py --config-path ./config_file_examples/ --config-name training_config.yaml \
    model.model_name=gru_fcn training.epochs=3
```

The pipeline prints a model summary, then trains for the configured epochs. After training it automatically:
- Exports the learner to `.pkl`
- Exports the model to `.onnx`
- Evaluates both and reports MAE / RMSE / R²
- Checks tsai ↔ ONNX numerical parity

---

## 5. Multi-target support

For multi-target regression, the model must map to `c_out > 1` outputs. Any custom class written following the template in §3 supports this automatically because the linear head size is `c_out`.

The trainer configures the output dimension from the target array. See the [models guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_regression_docs/models.md#multi-target-models) and verify that your architecture exports and runs on the target.

---

## 6. Architecture parameters contract

- All `arch_config` values must be JSON-serializable (no `nn.Module` instances — use string/int/float/bool).
- The only exception is `nn.ReLU` / `nn.GELU` etc. in existing tsai architectures, which tsai handles internally via its `act` parameter convention.
- For custom classes, use activation strings or instantiate inside `__init__` rather than passing module instances as constructor args.

---

## 7. Verify the ONNX export

After training, the pipeline automatically exports to ONNX and reports a parity check in the terminal:

```text
Exporting to ONNX...
[INFO] : tsai performance (test) - loss=..., mae=0.297000, rmse=0.303000, r_squared=0.412000
[INFO] : Float ONNX performance (test) - mae=0.297000, rmse=0.303000, r_squared=0.412000
[INFO] : Difference tsai vs ONNX (test) - mae_diff=0.000000, rmse_diff=0.000000, r_squared_diff=0.000000
```

A difference close to zero indicates that the ONNX export reproduces the tsai model. No additional script is required.
