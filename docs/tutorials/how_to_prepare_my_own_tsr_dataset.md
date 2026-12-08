# How to prepare your own time series regression dataset

This tutorial walks through the complete path from a raw dataset to a trained TSR model. The **Electric Motor Temperature (EMT)** dataset is used as a worked example — it covers all key concepts (feature engineering, EWMA expansion, multi-target regression, profile-based splits) that arise in real industrial deployments.

---

## 1. Understand the required tensor layout

This tutorial uses NPZ files in **tsai format**. The pipeline also accepts Monash datasets, single-file CSV splits, and DatasetFactory session folders; see the [dataset guide](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/docs/time_series_regression_docs/datasets.md).

```text
X shape: (n_samples, n_channels, seq_len)  — dtype float32
y shape: (n_samples,)                      — single-target, dtype float32
       or (n_samples, n_targets)           — multi-target, dtype float32
```

- `n_samples`: number of windows (one row = one prediction instance).
- `n_channels`: number of simultaneous feature channels.
- `seq_len`: number of time steps per window (fixed across all samples).
- `n_targets`: number of simultaneously predicted values.

> `axis=-1` is the time axis; `axis=1` is the channel axis (tsai convention). Do not confuse with `(n_samples, seq_len, n_channels)` (Keras convention).

---

## 2. Reference example — Electric Motor Temperature

### 2.1 Dataset description

The **Electric Motor Temperature** dataset was recorded on a dynamometer testbench at Paderborn University. It contains 80 measurement sessions (*profiles*) of a Permanent Magnet Synchronous Motor (PMSM) operated under varying load, speed, and cooling conditions, totalling over 200 hours of continuous monitoring at **2 Hz** sampling.

| Property | Value |
|---|---|
| Source | [Kaggle — Electric Motor Temperature](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature) |
| Paper | W. Kirchgässner, O. Wallscheid, J. Böcker — *"Estimating Electric Motor Temperatures With Deep Residual Machine Learning"*, IEEE TPEL, vol. 36, no. 7, pp. 7480–7488, 2021. [DOI: 10.1109/TPEL.2020.3045596](https://doi.org/10.1109/TPEL.2020.3045596) |
| Sampling rate | 2 Hz |
| Profiles | 80 measurement sessions |

**Raw columns** in `measures_v2.csv`:

| Column | Role | Description |
|---|---|---|
| `profile_id` | index | Measurement session identifier |
| `ambient` | input | Ambient temperature [°C] |
| `coolant` | input | Coolant temperature [°C] |
| `u_d` | input | d-axis stator voltage [V] |
| `u_q` | input | q-axis stator voltage [V] |
| `motor_speed` | input | Rotor angular speed [rad/s] |
| `i_d` | input | d-axis stator current [A] |
| `i_q` | input | q-axis stator current [A] |
| `pm` | **target** | Permanent-magnet temperature [°C] |
| `stator_yoke` | **target** | Stator yoke temperature [°C] |
| `stator_tooth` | **target** | Stator tooth temperature [°C] |
| `stator_winding` | **target** | Stator winding temperature [°C] |

### 2.2 Feature engineering

Three physics-derived features are added to the 7 raw inputs, following the approach in Kirchgässner et al. (2021):

| New feature | Formula | Physical meaning |
|---|---|---|
| `i_s` | `sqrt(i_d² + i_q²)` | Stator current magnitude [A] |
| `u_s` | `sqrt(u_d² + u_q²)` | Stator voltage magnitude [V] |
| `P_el` | `i_d·u_d + i_q·u_q` | Active electrical power [W] |

This gives **10 base features**: `ambient`, `coolant`, `u_d`, `u_q`, `motor_speed`, `i_d`, `i_q`, `i_s`, `u_s`, `P_el`.

### 2.3 EWMA feature expansion

Each of the 10 base features is kept as-is and also expanded into 4 Exponential Weighted Moving Average (EWMA) features at different lookback spans. This produces **50 input channels** total:

```text
50 channels = 10 base features × (1 raw + 4 EWMA spans)
```

The 4 spans, at 2 Hz sampling:

| Span (periods) | Duration | Thermal time constant captured |
|---|---|---|
| 840 | ~7 min | Stator winding fast transients |
| 1320 | ~11 min | Stator tooth transients |
| 3360 | ~28 min | Stator yoke slow transients |
| 6360 | ~53 min | Housing / ambient thermal drift |

These spans were identified empirically in the original deep-pmsm paper by correlating EWMA response times with the thermal time constants of each motor component [[Kirchgässner 2021](https://doi.org/10.1109/TPEL.2020.3045596)]. They ensure each feature stream encodes a distinct temporal horizon, giving the model both fast and slow thermal memory without increasing the sequence length.

EWMA is computed **per profile** with a pre-padding warm-up (temperature channels initialised to their first measured value) to avoid a cold-start bias at the beginning of each session.

### 2.4 Window extraction

Each profile is sliced into non-overlapping windows of **32 timesteps** (16 s at 2 Hz, stride = 32). The target label for each window is the temperature value at the **last** timestep — the *online thermal estimation* setting: predict the motor temperature at the current instant given the preceding 16 s of observations.

Window shape per sample: `(n_channels=50, seq_len=32)` → `input_shape: [1, 50, 32]`.

### 2.5 Profile split

Profiles are always split by **session** (not by window) to prevent data leakage across the train/test boundary:

| Split | Profile IDs | Purpose |
|---|---|---|
| Test (held out) | `{10–19, 70–76, 78, 79}` | Final evaluation only |
| Val | 20% of remaining, random (seed = 42) | Early stopping |
| Train | 80% of remaining | Model training |

### 2.6 Prepare the NPZ files

Download `measures_v2.csv` from [Kaggle](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature) and place it in `time_series_regression/datasets/`. Then save the script below as `prepare_emt.py` in the `time_series_regression/` root and run it once:

```bash
# From time_series_regression/
python prepare_emt.py
```

```python
"""Prepare Electric Motor Temperature NPZ datasets from measures_v2.csv.

Outputs:
  datasets/ElectricMotorTemperature/
    single/
      training_data.npz   validation_data.npz   test_data.npz
      quantization_data.npz  prediction_data.npz
    multi/
      training_data.npz   validation_data.npz   test_data.npz
      quantization_data.npz  prediction_data.npz

Usage (from time_series_regression/):
  python prepare_emt.py
  python prepare_emt.py --csv path/to/measures_v2.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ── Constants ─────────────────────────────────────────────────────────────────
WINDOW   = 32       # timesteps  (16 s @ 2 Hz)
STRIDE   = 32       # non-overlapping windows
SEED     = 42
VAL_FRAC = 0.20
QUANT_FRAC = 0.20
PREDICTION_SAMPLES = 20

RAW_FEATURES   = ["ambient", "coolant", "u_d", "u_q", "motor_speed", "i_d", "i_q"]
ENG_FEATURES   = ["i_s", "u_s", "P_el"]          # physics-derived (deep-pmsm)
EWMA_SPANS     = [840, 1320, 3360, 6360]           # periods at 2 Hz
TARGETS_SINGLE = ["pm"]
TARGETS_MULTI  = ["pm", "stator_tooth", "stator_yoke", "stator_winding"]
TEST_PROFILES  = {10,11,12,13,14,15,16,17,18,19,70,71,72,73,74,75,76,78,79}

# ── Feature engineering ───────────────────────────────────────────────────────
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["i_s"]  = np.sqrt(df["i_d"]**2 + df["i_q"]**2)
    df["u_s"]  = np.sqrt(df["u_d"]**2 + df["u_q"]**2)
    df["P_el"] = df["i_d"]*df["u_d"] + df["i_q"]*df["u_q"]
    return df

# ── EWMA per profile ──────────────────────────────────────────────────────────
def ewma_features(feat_df: pd.DataFrame) -> pd.DataFrame:
    max_span = max(EWMA_SPANS)
    pad = pd.DataFrame(np.zeros((max_span, len(feat_df.columns))), columns=feat_df.columns)
    for col in ("ambient", "coolant"):
        if col in feat_df.columns:
            pad[col] = float(feat_df.iloc[0][col])
    padded = pd.concat([pad, feat_df], ignore_index=True)
    parts = [
        padded.ewm(span=s).mean().rename(columns=lambda c: f"{c}_ewma_{s}")
        for s in EWMA_SPANS
    ]
    return pd.concat(parts, axis=1).astype(np.float32).iloc[max_span:].reset_index(drop=True)

# ── Sliding windows ───────────────────────────────────────────────────────────
def windows(features: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = len(features)
    xs, ys = [], []
    for s in range(0, T - WINDOW + 1, STRIDE):
        xs.append(features[s:s+WINDOW].T)          # (n_channels, WINDOW)
        ys.append(targets[s + WINDOW - 1])          # label at last step
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)

# ── Build windows over a list of profiles ─────────────────────────────────────
def build(df, profiles, feat_cols, target_cols, use_ewma):
    xs, ys = [], []
    for pid in sorted(profiles):
        p = df[df["profile_id"] == pid].reset_index(drop=True)
        if len(p) < WINDOW:
            continue
        feat = p[feat_cols].reset_index(drop=True)
        if use_ewma:
            feat = pd.concat([feat, ewma_features(feat)], axis=1)
        t = p[target_cols].values
        if t.shape[1] == 1:
            t = t[:, 0]
        X, y = windows(feat.values.astype(np.float32), t)
        xs.append(X); ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)

# ── Save ──────────────────────────────────────────────────────────────────────
def save(out: Path, stem: str, X, y=None):
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{stem}.npz"
    if y is not None:
        np.savez(path, X=X, y=y)
        print(f"  {path.name}  X{list(X.shape)}  y{list(y.shape)}")
    else:
        np.savez(path, X=X)
        print(f"  {path.name}  X{list(X.shape)}  (no y)")

# ── Main ──────────────────────────────────────────────────────────────────────
def main(csv_path: Path) -> None:
    df = add_features(pd.read_csv(csv_path))
    all_profiles = sorted(df["profile_id"].unique())
    test_p  = [p for p in all_profiles if int(p) in TEST_PROFILES]
    rest    = [p for p in all_profiles if int(p) not in TEST_PROFILES]
    train_p, val_p = train_test_split(rest, test_size=VAL_FRAC, random_state=SEED)
    train_p, val_p = sorted(train_p), sorted(val_p)
    rng = np.random.default_rng(SEED)

    feat_cols = RAW_FEATURES + ENG_FEATURES
    base = Path("datasets/ElectricMotorTemperature") / "single"

    for targets, sub in [(TARGETS_SINGLE, base), (TARGETS_MULTI, base.parent / "multi")]:
        label = "single" if len(targets) == 1 else "multi4"
        print(f"\n{'='*60}\nVariant: {label}  →  {sub}")
        X_tr, y_tr = build(df, train_p, feat_cols, targets, use_ewma=True)
        X_va, y_va = build(df, val_p,   feat_cols, targets, use_ewma=True)
        X_te, y_te = build(df, test_p,  feat_cols, targets, use_ewma=True)
        n_q = min(len(X_tr), max(256, int(len(X_tr) * QUANT_FRAC)))
        idx = rng.choice(len(X_tr), n_q, replace=False)
        save(sub, "training_data",    X_tr, y_tr)
        save(sub, "validation_data",  X_va, y_va)
        save(sub, "test_data",        X_te, y_te)
        save(sub, "quantization_data",X_tr[idx])
        save(sub, "prediction_data",  X_te[:PREDICTION_SAMPLES], y_te[:PREDICTION_SAMPLES])
    print("\nDone.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path,
                   default=Path("datasets/measures_v2.csv"))
    args = p.parse_args()
    main(args.csv)
```

This writes:

```text
datasets/ElectricMotorTemperature/
├── single/
│   ├── training_data.npz     # X:(N,50,32)  y:(N,)    target: pm
│   ├── validation_data.npz
│   ├── test_data.npz
│   ├── quantization_data.npz # X only — for PTQ calibration
│   └── prediction_data.npz   # X:(20,50,32)  y:(20,)    target: pm
└── multi/
  ├── training_data.npz # X:(N,50,32)  y:(N,4)  targets: pm, stator_tooth, stator_yoke, stator_winding
    ├── validation_data.npz
    ├── test_data.npz
    ├── quantization_data.npz
    └── prediction_data.npz # X:(20,50,32)  y:(20,4)  targets: pm, stator_tooth, stator_yoke, stator_winding
```

### 2.7 Verify the files

```python
import numpy as np

d = np.load("datasets/ElectricMotorTemperature/single/training_data.npz")
X, y = d[d.files[0]], d[d.files[1]]
print(f"X: {X.shape}, dtype={X.dtype}")   # (N, 50, 32), float32
print(f"y: {y.shape}, dtype={y.dtype}")   # (N,), float32
print(f"NaN in X: {np.isnan(X).sum()}, NaN in y: {np.isnan(y).sum()}")

d_mt = np.load("datasets/ElectricMotorTemperature/multi/training_data.npz")
Xm, ym = d_mt[d_mt.files[0]], d_mt[d_mt.files[1]]
print(f"X: {Xm.shape}, dtype={Xm.dtype}")   # (N, 50, 32), float32
print(f"y: {ym.shape}, dtype={ym.dtype}")   # (N, 4), float32
```

---

## 3. Configuration

### 3.1 Single-target — predict `pm`

Save the following configuration as `emt_training.yaml` in the `time_series_regression/` directory after preparing the NPZ files:

```yaml
general:
  project_name: time_series_regression
  logs_dir: logs
  saved_models_dir: saved_models
  display_figures: True
  global_seed: 123
  deterministic_ops: True

model:
  model_name: fcnplus
  input_shape: [1, 50, 32]

operation_mode: training

dataset:
  dataset_name: electric_motor_temperature
  training_path:   datasets/ElectricMotorTemperature/single/training_data.npz
  validation_path: datasets/ElectricMotorTemperature/single/validation_data.npz
  test_path:       datasets/ElectricMotorTemperature/single/test_data.npz

preprocessing:
  apply_fft: false
  standardization: true

training:
  batch_size: 128
  epochs: 250
  optimizer:
    Adam:
      learning_rate: 0.001
  early_stopping:
    patience: 30

mlflow:
  uri: ./experiments_outputs/mlruns

hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

### 3.2 Multi-target — predict all four temperatures

No special flag is needed. The pipeline detects multi-target from the `y` array shape automatically.

Two changes vs single-target:
1. Point to the `multi/` NPZ files.
2. Use a distinct `dataset_name` to identify the dataset in logs and when resolving a named pretrained model.

```yaml
dataset:
  dataset_name: electric_motor_temperature_multi
  training_path:   datasets/ElectricMotorTemperature/multi/training_data.npz
  validation_path: datasets/ElectricMotorTemperature/multi/validation_data.npz
  test_path:       datasets/ElectricMotorTemperature/multi/test_data.npz
```

Training filenames use the internal loader key, not the supplied `dataset_name` or target count. With the same model and input shape, both NPZ runs therefore produce the stem `fcnplus_tsai_npz_1x50x32_float32`. Keep the single- and multi-target runs in distinct Hydra output directories, and rename their exports if you copy them into the same directory.

### 3.3 Small labeled prediction set

The generator writes up to 20 samples from the test split to each prediction split, including the matching target values. For a test split with at least 20 windows, the shapes are:

| Dataset | Prediction path | Target names | Shapes |
|---|---|---|---|
| Single-target | `datasets/ElectricMotorTemperature/single/prediction_data.npz` | `pm` | `X:(20,50,32)`, `y:(20,)` |
| Multi-target | `datasets/ElectricMotorTemperature/multi/prediction_data.npz` | `pm`, `stator_tooth`, `stator_yoke`, `stator_winding` | `X:(20,50,32)`, `y:(20,4)` |

Use the matching path in a prediction config. For the multi-target case, also select the trained four-output model and set `dataset_name` to `electric_motor_temperature_multi`:

```yaml
operation_mode: prediction

dataset:
  dataset_name: electric_motor_temperature_multi  # use electric_motor_temperature for single-target
  training_path: datasets/ElectricMotorTemperature/multi/training_data.npz
  prediction_path: datasets/ElectricMotorTemperature/multi/prediction_data.npz
```

The prediction loader reads `X` as the first NPZ array and `y` as the second, so the target values remain aligned with the selected input windows and can be included in prediction reports and plots.

---

## 4. Multi-target BalancedMSELoss

The four motor temperatures span different ranges and can have different variances depending on the drive cycle. Standard MSELoss would be dominated by the target with the largest variance, biasing the model away from the smaller-variance components.

When `y` has at least two target columns, the trainer uses **BalancedMSELoss**, which normalizes each target's squared error by its training-split variance:

$$\mathcal{L} = \frac{1}{T}\sum_{k=1}^{T} \frac{(\hat{y}_k - y_k)^2}{\sigma_k^2}$$

Predictions remain in the target's original units. The training log identifies the selected loss and the measured target standard deviations; the values depend on your data:

```text
[INFO] : Multi-target detected — using BalancedMSELoss (y_std=[...])
```

---

## 5. Adapt for your own dataset

The same pipeline works for any dataset that can be represented as NPZ files in tsai format. Use the EMT preparation script as a template.

### 5.1 Minimal preparation

```python
import numpy as np

# your_X: (N, n_channels, seq_len)   float32
# your_y: (N,) or (N, n_targets)     float32

n = len(your_X)
idx = np.random.default_rng(42).permutation(n)
n_train, n_val = int(0.70 * n), int(0.15 * n)

np.savez("train.npz", X=your_X[idx[:n_train]],
                       y=your_y[idx[:n_train]])
np.savez("val.npz",   X=your_X[idx[n_train:n_train+n_val]],
                       y=your_y[idx[n_train:n_train+n_val]])
np.savez("test.npz",  X=your_X[idx[n_train+n_val:]],
                       y=your_y[idx[n_train+n_val:]])
```

> If your data has a session/profile structure, split by session rather than by window to prevent leakage — see the `prepare_emt.py` script above for a complete reference implementation.

### 5.2 Auto-split from a single file

```yaml
dataset:
  dataset_name: my_dataset
  training_path:    ./datasets/my_dataset/train.npz
  validation_split: 0.15
  test_split:       0.10
  seed: 42
```

### 5.3 Dedicated quantization calibration set

```yaml
dataset:
  training_path:     ./datasets/my_dataset/train.npz
  quantization_path: ./datasets/my_dataset/calib.npz  # X only, no y needed
```

If absent, draw from the training set:

```yaml
dataset:
  quantization_split: 0.05
```

---

## 6. Run

```bash
# From time_series_regression/
python stm32ai_main.py --config-path . --config-name emt_training.yaml
```

At startup the pipeline prints dataset information. The following counts are illustrative; verify the detected shapes and counts for your own files:

```text
[INFO] : Dataset name: electric_motor_temperature
[INFO] : Split `train` sample count: 12847
[INFO] : Split `valid` sample count: 2891
[INFO] : Split `test` sample count: 4621
[INFO] : DataLoader `train` batches: 101
[INFO] : DataLoader `valid` batches: 23
```

At the end of training, metrics, training curves, and prediction scatter plots are saved, and the model is exported to ONNX — all without additional scripts.
