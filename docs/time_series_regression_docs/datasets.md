# Time Series Regression (TSR) datasets

This document describes the datasets supported by the TSR pipeline: the 15 built-in Monash datasets and three ways to bring your own data — pre-windowed NPZ files, single-file CSV splits, and raw multi-file DatasetFactory CSV exports (including multi-target regression).

## 1. Dataset Resolution Flow

When `dataset_name` is set, the pipeline resolves the dataset in this order:

```text
dataset_name  ──►  Is it in the Monash regression list?
                         │
            ┌────────────┴──────────────────────┐
           YES                                   NO
            │                                    │
     Is it cached locally?           Is the split path a directory?
     (datasets/<name>/X_train.npy…)              │
            │                        ┌───────────┴──────────┐
     ┌──────┴──────┐                YES                      NO
    YES             NO               │                        │
     │               │       Load DatasetFactory CSVs   Is the path a `.csv` file?
  Load from     Download from  (multi-session folder or         │
  local disk    Zenodo          single-session directory)  ┌────┴────┐
  (automatic)                         │                   YES        NO
                                Apply windowing             │          │
                                per session            Load single  Load .npz file
                                (window_length required) CSV file   (pre-windowed)
```

**Which format should I use?**

| Your data looks like… | Use |
|---|---|
| Pre-windowed NumPy arrays, already shaped `(N, C, L)` | [3.1 NPZ format](#31-required-npz-format) |
| One flat table (rows = timesteps, columns = channels/target) per split | [3.5 Single-file CSV format](#35-single-file-csv-format) |
| One CSV file per sensor, optionally one folder per recording session | [3.6 DatasetFactory CSV multi-file format](#36-datasetfactory-csv-multi-file-format) |

**Key config attributes:**

| Attribute | Role |
|---|---|
| `dataset.dataset_name` | Primary lookup key |
| `dataset.dataset_path` | Root directory for Monash cache (default: `./datasets`) |
| `dataset.training_path` | `.npz` file, single `.csv` file, **or** DatasetFactory folder (multi-session or single-session) for training split |
| `dataset.validation_path` | Same three options as `training_path`, for validation split (optional) |
| `dataset.test_path` | Same three options as `training_path`, for test split (optional) |
| `dataset.quantization_path` | Same three options as `training_path`, for PTQ calibration (optional) |
| `dataset.prediction_path` | Same three options as `training_path`, for prediction mode (optional) |
| `dataset.sensors_to_use` | List of feature channels: column names **or integer positions** for single-file CSV `long` layout — see [§3.5.1](#35-single-file-csv-format); CSV base-names only for DatasetFactory folder mode — see [§3.6](#36-datasetfactory-csv-multi-file-format) |
| `dataset.target_name` | CSV base-name **or list of names** for the target signal(s), **DatasetFactory folder mode only**. Single string → single-target; YAML list → multi-target |
| `dataset.csv_layout` | Single-file CSV layout: `long` *(default)* or `wide` — see [§3.5](#35-single-file-csv-format) |
| `dataset.target` | Single-file CSV target column(s): name(s), integer position(s), or `null` — see [§3.5.3](#35-single-file-csv-format) |
| `dataset.validation_split` | Fraction carved out of train when `validation_path` is absent (default: `0.2`) |
| `dataset.test_split` | Fraction carved out for test (default: `0.2`) |
| `dataset.quantization_split` | Fraction of `training_path` drawn for PTQ calibration when `quantization_path` is absent — see [§3.4](#34-quantization-split) |
| `dataset.seed` | Reproducibility seed for auto-splits (default: `123`) |
| `dataset.reshape_pattern` | `einops` pattern that unflattens a single-file CSV `wide`-layout row into its per-sample shape — mandatory for `wide`, unused otherwise |
| `dataset.reshape_axes` | Axis sizes for `reshape_pattern` (at most one axis may be left for einops to infer) |

---

## 2. Built-in Monash Datasets

The following 15 datasets from the [Monash Time Series Regression Archive](http://tseregression.org/) are supported out of the box. They download automatically on first use and are cached locally.

### 2.1 Dataset catalogue

| # | `dataset_name` | Channels | Seq. length | ~Train samples | Targets | Contains NaN |
|---|---|---|---|---|---|---|
| 1 | `AppliancesEnergy` | 26 | 144 | ~400 | Single | **Yes** |
| 2 | `AustraliaRainfall` | 1 | 24 | ~67 000 | Single | **Yes** |
| 3 | `BeijingPM10Quality` | 10 | 24 | ~7 500 | Single | **Yes** |
| 4 | `BeijingPM25Quality` | 10 | 24 | ~7 500 | Single | **Yes** |
| 5 | `BenzeneConcentration` | 8 | 24 | ~400 | Single | **Yes** |
| 6 | `Covid3Month` | 1 | 84 | ~266 | Single | No |
| 7 | `FloodModeling1` | 1 | 266 | ~550 | Single | No |
| 8 | `FloodModeling2` | 1 | 266 | ~900 | Single | No |
| 9 | `FloodModeling3` | 1 | 266 | ~900 | Single | No |
| 10 | `HouseholdPowerConsumption1` | 7 | 1 440 | ~1 000 | Single | **Yes** |
| 11 | `HouseholdPowerConsumption2` | 7 | 1 440 | ~1 000 | Single | **Yes** |
| 12 | `IEEEPPG` | 4 | 400 | ~200 | Single | No |
| 13 | `LiveFuelMoistureContent` | 7 | 365 | ~1 200 | Single | **Yes** |
| 14 | `NewsHeadlineSentiment` | 1 | 144 | ~1 800 | Single | No |
| 15 | `NewsTitleSentiment` | 1 | 144 | ~1 800 | Single | No |

> **Note:** All Monash datasets are single-target. For multi-target regression, use an external NPZ dataset (see §3).

### 2.2 ONNX input shape

The ONNX input shape for STEdgeAI is `[1, n_channels, seq_len]` (batch = 1 for embedded deployment). Examples:

```yaml
# FloodModeling1
model:
  input_shape: [1, 1, 266]

# AppliancesEnergy
model:
  input_shape: [1, 26, 144]

# HouseholdPowerConsumption1
model:
  input_shape: [1, 7, 1440]
```

When `apply_fft: true`, `input_shape`'s last dimension is the number of frequency
bins the pipeline keeps after the FFT — it no longer needs to be derived from the
raw sequence length:

```yaml
# FloodModeling1 with FFT, keeping 134 frequency bins
model:
  input_shape: [1, 1, 134]
```

The raw window must be long enough to produce at least that many bins
(`rfft` of a window of length `L` produces `L // 2 + 1` bins), otherwise loading
raises a clear error asking you to increase `preprocessing.window_length`. The
pipeline always prints the detected shapes at load time to help you confirm the
correct `input_shape`.

### 2.3 NaN handling

Datasets marked *Contains NaN* have samples with non-finite feature or target values. The pipeline **automatically drops** those samples and prints the count:

```text
[INFO] : Dropping 42 samples with non-finite values from `AppliancesEnergy:train`.
```

No manual pre-cleaning is required.

### 2.4 Minimal config

The simplest possible config to start training with a Monash dataset:

```yaml
model:
  model_name: fcnplus

operation_mode: training

dataset:
  dataset_name: FloodModeling1   # must match the list in §2.1 exactly

preprocessing:
  apply_fft: false
  standardization: true          # z-normalises using train stats only

training:
  batch_size: 64
  epochs: 50
  optimizer:
    Adam:
      learning_rate: 0.001
  early_stopping:
    patience: 10
```

The pipeline will: check that `FloodModeling1` is a known Monash dataset → look for a local cache → download from Zenodo on first run → drop NaN samples → standardize → build dataloaders.

---

## 3. External Datasets (NPZ and CSV)

### 3.1 Required NPZ format

Each split must be a single `.npz` file with exactly two arrays (in order):
- **First array** — features `X` of shape `(n_samples, n_channels, seq_len)`, dtype `float32`.
- **Second array** — targets `y` of shape `(n_samples,)` for single-target or `(n_samples, n_targets)` for multi-target, dtype `float32`.

```python
import numpy as np

# Single-target
X = np.random.randn(800, 3, 128).astype("float32")
y = np.random.randn(800).astype("float32")
np.savez("train.npz", X=X, y=y)

# Multi-target (4 outputs)
y_multi = np.random.randn(800, 4).astype("float32")
np.savez("train_multi.npz", X=X, y=y_multi)
```

> The pipeline reads the first key as features and the second key as targets, regardless of key names.

### 3.2 Configuration

```yaml
dataset:
  dataset_name: my_sensor_dataset   # free-form name (not in Monash list)

  training_path:   ./datasets/my_dataset/train.npz
  validation_path: ./datasets/my_dataset/val.npz    # optional
  test_path:       ./datasets/my_dataset/test.npz   # optional
  quantization_path:                                # optional calibration set
  prediction_path:                                  # optional for prediction mode

  validation_split: 0.15   # used when validation_path is absent
  test_split: 0.10         # used when test_path is absent
  seed: 42
```

### 3.3 Auto-split behaviour

When `validation_path` or `test_path` are absent, splits are carved out of the training set before training starts:

```text
training_path (N samples)
        │
        ├─── validation_split × N  →  validation set
        ├─── test_split × (N - validation_split × N )       →  test set
        └─── remainder             →  training set (used for fitting)
```

The split is deterministic (controlled by `seed`). The original NPZ file is never modified.

### 3.4 Quantization split

To use a dedicated calibration set for PTQ, either provide `quantization_path` or control the split with `quantization_split`:

```yaml
dataset:
  quantization_path: ./datasets/my_dataset/calib.npz   # explicit calibration file
```

```yaml
dataset:
  quantization_split: 0.5   # 50 % of training samples drawn for PTQ calibration
```

`quantization_split` behaviour:

| Value | Effect |
|---|---|
| `1.0` *(default)* | All training samples used for calibration |
| `0.0–1.0` (exclusive) | Random subset of that fraction |
| `0.0` | Parsed as the default `1.0` in quantization modes; do not use it to disable calibration |

> A dedicated `quantization_path` is used as provided instead of sampling the training set. For operation modes that do not involve quantization, the parser sets `quantization_split` to `0.0`.

Aim for 200–1000 diverse samples. Do not use test data for calibration.

### 3.5 Single-file CSV format

One plain CSV file per split — no session folders, no per-sensor files. Two layouts are supported, selected with
`dataset.csv_layout`:

| `csv_layout` | Each row is… | Needs |
|---|---|---|
| `long` *(default)* | one timestep — columns are channels (+ target) | `preprocessing.window_length` |
| `wide` | one complete, already-windowed sample, flattened into a single row | `dataset.reshape_pattern` |

To tell which layout a file uses: a `long` row has as many values as there are sensors; a `wide` row has as many
values as `n_channels × seq_len` (typically hundreds or thousands).

The header row is optional and auto-detected: the first row is treated as a header as soon as one of its cells
fails to parse as a number; otherwise, columns are referred to by position only. Nothing needs to be configured
for this — it works either way.

#### 3.5.1 `long` layout

```text
train.csv                                    train.csv (no header — works too)
─────────────────────────────                ─────────────────────────────
acc_x,acc_y,temp,target                       0.12,-0.03,24.1,0.87
0.12,-0.03,24.1,0.87                          0.15,-0.01,24.2,0.85
0.15,-0.01,24.2,0.85                          ...
...
```

```yaml
dataset:
  dataset_name: my_csv_dataset        # free-form name (not in Monash list)

  training_path:   ./datasets/train.csv
  validation_path: ./datasets/val.csv   # optional
  test_path:       ./datasets/test.csv  # optional

  csv_layout: long                    # optional — this is the default
  target: target                      # column name (header present) — see §3.5.3
  sensors_to_use:                     # optional — feature columns, in this order
    - acc_x
    - acc_y

preprocessing:
  window_length: 200    # required — CSV rows are timesteps, not pre-built samples
  overlap: 0.5
  target_aggregation: mean
```

- Omitting `dataset.sensors_to_use` selects every column that isn't the target, in file order.
- `dataset.sensors_to_use` accepts column names (header required) and/or integer positions (0-based, negative
  indices allowed, work with or without a header) — a single list must be all names or all positions, not a mix,
  same rule as `dataset.target` (see [§3.5.3](#35-single-file-csv-format)). It only applies to `long` layout.
- **What the pipeline does:** resolves `target`/`sensors_to_use` to column positions, stacks the feature columns
  into `X` of shape `(T, C)` and the target column(s) into `y` of shape `(T,)`/`(T, n_targets)`, then applies
  windowing (`preprocessing.window_length`) to produce fixed-length samples `(N_windows, C, window_length)` —
  same windowing behavior as [§3.6](#36-datasetfactory-csv-multi-file-format) DatasetFactory CSVs.
- Multiple recording sessions, multiple files per sensor, or automatic multi-rate alignment require
  [§3.6 DatasetFactory CSV multi-file format](#36-datasetfactory-csv-multi-file-format) instead.

#### 3.5.2 `wide` layout

tsai (and the ONNX models it exports) work with data shaped `(n_samples, n_variables, seq_len)`. In `wide`
layout, each CSV row is a flat list of numbers that packs one or more of these samples, and
`dataset.reshape_pattern` tells the loader how to unpack it. It is **mandatory** for `wide` layout — without it,
the loader has no way to know how a row's numbers should be grouped.

There are two cases — pick the one that matches the data. In both, only the two `reshape_axes` numbers change
between examples; the rest of the template can be copied as-is.

**Case A — each row is exactly one sample.** The row length equals `n_variables × seq_len`.

```yaml
dataset:
  csv_layout: wide
  target: -1                          # last column holds the target — see §3.5.3
  reshape_pattern: "n (v t) -> n v t"
  reshape_axes:
    v: 2                              # number of variables; seq_len is worked out automatically
```

Example: a row of 1024 numbers with `v: 2` → each row becomes one sample of shape `(2, 512)` (`seq_len` works out
to `1024 / 2 = 512`). `model.input_shape` would then be `[1, 2, 512]`.

Small illustration with 2 variables and 2 timesteps (row length `2 × 2 = 4`), one target column appended —
both rows below use the exact same 4 values, just in a different order, and produce the same sample:

```text
Grouped     row: v0_t0, v0_t1, v1_t0, v1_t1, T        (all of variable 0 first, then all of variable 1)
  reshape_pattern: "n (v t) -> n v t"   reshape_axes: {v: 2}

Interleaved row: v0_t0, v1_t0, v0_t1, v1_t1, T        (both variables at t0, then both at t1)
  reshape_pattern: "n (t v) -> n v t"   reshape_axes: {v: 2}

Both produce the same sample:  variable 0 = [v0_t0, v0_t1]   variable 1 = [v1_t0, v1_t1]   target = T
```

**Case B — each row packs several samples end to end.** The row length equals
`samples_per_row × n_variables × seq_len`.

```yaml
dataset:
  csv_layout: wide
  target: -1
  reshape_pattern: "n (s v t) -> (n s) v t"
  reshape_axes:
    s: 2                              # samples packed in each row
    v: 2                              # number of variables per sample; seq_len is worked out automatically
```

Example: a row of 2048 numbers with `s: 2` and `v: 2` → each row becomes **2** samples, each of shape `(2, 512)`
(`seq_len` works out to `2048 / (2 × 2) = 512`). 100 CSV rows produce 200 samples this way. `model.input_shape`
is still `[1, 2, 512]` — the same per-sample shape as Case A, just more samples came out of fewer rows. The
target column is repeated automatically so every sample keeps its row's original value.

Small illustration with 2 samples packed per row, each with 2 variables and 2 timesteps
(row length `2 × 2 × 2 = 8`), one target column appended — both rows below use the exact same 8 values,
just in a different order, and produce the same 2 samples:

```text
Grouped     row: s0_v0_t0, s0_v0_t1, s0_v1_t0, s0_v1_t1, s1_v0_t0, s1_v0_t1, s1_v1_t0, s1_v1_t1, T
  reshape_pattern: "n (s v t) -> (n s) v t"   reshape_axes: {s: 2, v: 2}
  (sample 0 entirely, then sample 1 entirely)

Interleaved row: s0_v0_t0, s0_v1_t0, s0_v0_t1, s0_v1_t1, s1_v0_t0, s1_v1_t0, s1_v0_t1, s1_v1_t1, T
  reshape_pattern: "n (s t v) -> (n s) v t"   reshape_axes: {s: 2, v: 2}
  (within each sample: both variables at t0, then both at t1)

Both produce the same 2 samples:
  sample 0 — variable 0 = [s0_v0_t0, s0_v0_t1]   variable 1 = [s0_v1_t0, s0_v1_t1]   target = T
  sample 1 — variable 0 = [s1_v0_t0, s1_v0_t1]   variable 1 = [s1_v1_t0, s1_v1_t1]   target = T
```

Both templates read numbers in order: the first chunk of the row becomes the first variable of the first
sample, the next chunk becomes the second variable, and so on, starting a new sample every `n_variables × seq_len`
values — unless the row is interleaved instead, as shown above. Other arrangements are possible too; see the
[einops documentation](https://einops.rocks/) for the general pattern syntax.

**Rules and caveats**

- `dataset.reshape_axes` only needs the sizes that aren't already implied by the row length — leave out at most
  one value (usually `seq_len`) and it is filled in automatically. Giving every size explicitly also works and
  acts as an extra safety check.
- `dataset.sensors_to_use` does not apply to `wide` layout — there are no per-column names for a flattened row.
- `preprocessing.window_length` must **not** be set for `wide` data — rows already contain complete samples.
- The per-sample shape must be `(n_variables, seq_len)`, in that order, for tsai-native models (training from
  scratch, or a pretrained `.pkl` tsai learner) — swapping the order silently produces a garbage-trained model
  rather than a loud error.

#### 3.5.3 dataset.target — selecting the target column(s)

One key selects the target for both layouts:

| Value | Meaning |
|---|---|
| `target: temp` *(a name)* | Column named `temp` — requires a header |
| `target: -1` *(default)* | Last column — works with or without a header |
| `target: 0` | First column |
| `target: [-2, -1]` | Multi-target — last two columns, in that order (`y[:, 0]`, `y[:, 1]`) |
| `target: [temp, pressure]` | Multi-target — by name (requires a header) |
| `target: null` | This split's file has no target column at all (feature-only, e.g. prediction input) |

A single list must be all names or all positions, not a mix. Integer positions use standard Python indexing
(`0` = first column, `-1` = last column) and work whether or not the file has a header.

### 3.6 DatasetFactory CSV multi-file format

The pipeline can load raw sensor data directly from **DatasetFactory CSV exports** without requiring a pre-built NPZ file. This enables you to record as many acquisition sessions as you need and point the pipeline at a root folder — no manual NPZ construction required.

**CSV file contract:**
- First row: column headers (ignored).
- First column: timestamps in seconds (used for multi-rate alignment).
- Remaining columns: numeric sensor channels (`float32`).
- CSV filenames are **identical** across sessions (same sensor → same filename).

---

**Folder mode (recommended)** — point each split path to a root directory that contains one sub-directory per recording session:

```text
./datasets/
  train_sessions/
    20260630_10_15_00_Exported/
      iis2mdc_mag.csv
      lps22hh_press.csv
      lps22hh_temp.csv
    20260630_11_30_00_Exported/
      iis2mdc_mag.csv
      lps22hh_press.csv
      lps22hh_temp.csv
  val_sessions/
    20260701_09_00_00_Exported/
      ...
```

Configure the dataset section with the two new keys `sensors_to_use` (feature CSVs to load) and `target_name` (target CSV base-name, or list of base-names for multi-target):

```yaml
# ── Single-target example ────────────────────────────────────────────────────
dataset:
  dataset_name: my_sensor_recording
  training_path:   ./datasets/train_sessions/    # folder of session sub-directories
  validation_path: ./datasets/val_sessions/
  test_path:       ./datasets/test_sessions/
  sensors_to_use:
    - iis2mdc_mag       # CSV base-name, .csv extension optional
    - lps22hh_press
  target_name: lps22hh_temp    # single target — string

preprocessing:
  window_length: 200                  # required — windows applied per session
  overlap: 0.5
  target_aggregation: mean
  resampling_interpolation: linear    # align sensors at different sampling rates
```

```yaml
# ── Multi-target example ─────────────────────────────────────────────────────
dataset:
  dataset_name: my_sensor_recording
  training_path:   ./datasets/train_sessions/
  sensors_to_use:
    - iis2mdc_mag
  target_name:                         # multi-target — YAML list
    - lps22hh_temp
    - lps22hh_press

preprocessing:
  window_length: 200
  overlap: 0.5
  target_aggregation: mean
```

Windowing is applied **per session** before concatenation, so no window ever spans across a session boundary.

---

**Single-session mode** — when the path points to a directory that contains the CSV files directly (no sub-directories), the directory itself is treated as a single recording session. No extra configuration is needed — the same `sensors_to_use` / `target_name` keys apply:

```text
./datasets/
  train_session/            ← pass this path as training_path
    iis2mdc_mag.csv
    lps22hh_press.csv
    lps22hh_temp.csv
```

```yaml
dataset:
  training_path: ./datasets/train_session/   # single session — CSVs are directly here
  sensors_to_use:
    - iis2mdc_mag
    - lps22hh_press
  target_name: lps22hh_temp
```

---

**What the pipeline does (folder mode):**

1. Loads each CSV with `numpy.genfromtxt` (no pandas dependency).
2. Reads the timestamp column (first column) for alignment and concatenates the remaining sensor channels horizontally: shape `(T, C_total)`.
3. Loads the **target CSV(s)** named by `dataset.target_name` when set (string → single target, list → multi-target). This setting applies to every folder split, including calibration and prediction. It can be omitted for feature-only inference when no folder-based training split is supplied; a folder-based `training_path`, including one used to recompute standardization, requires targets.
4. **Aligns multi-rate signals** when `preprocessing.resampling_interpolation` is set (see §5 below).
5. Applies **windowing per session** when `preprocessing.window_length` is set, producing fixed-length windows of shape `(N_windows, C, W)`. Windowing per session prevents any window from spanning a session boundary.
6. **Drops windows containing non-finite values** (NaN / Inf) after windowing and prints the count.
7. Concatenates all valid windows from all sessions into the final split bundle.

> **Important:** CSV splits are continuous time series. You **must** set `preprocessing.window_length` to convert them into fixed-length samples before training.

> **Multi-rate sensors:** If your sensor CSVs are recorded at different frequencies (different row counts), set `preprocessing.resampling_interpolation: linear` (or `zero_order_hold`) to automatically align them before concatenation. Without this key the pipeline requires all feature and target CSVs to have the same number of rows.

> **NaN / Inf handling:** For DatasetFactory CSV data, non-finite value removal is applied **after windowing** — entire windows containing at least one non-finite value are dropped. This ensures that the windowing stride is unaffected by gap removal and that no partial windows are introduced.

---

## 4. Multi-target Regression

Multi-target regression means the model predicts more than one numeric value per sample simultaneously.

**Data format** — only the shape of `y` changes:

| Mode | `y` shape |
|---|---|
| Single-target | `(n_samples,)` or `(n_samples, 1)` |
| Multi-target | `(n_samples, n_targets)` where `n_targets > 1` |

**Config** — no special flag required; the pipeline detects the number of targets automatically:

```yaml
# ── NPZ multi-target ──────────────────────────────────────────────────────────
dataset:
  dataset_name: flood_4targets
  training_path: ./datasets/flood_4targets/train.npz   # y shape: (N, 4)
  test_path:     ./datasets/flood_4targets/test.npz
```

```yaml
# ── DatasetFactory folder multi-target ───────────────────────────────────────
# Specify target_name as a YAML list — one CSV base-name per target.
dataset:
  dataset_name: my_multi_sensor
  training_path: ./datasets/train_sessions/
  sensors_to_use:
    - iis2mdc_mag
  target_name:
    - lps22hh_temp    # first target  → y[:, 0]
    - lps22hh_press   # second target → y[:, 1]

preprocessing:
  window_length: 200
  overlap: 0.5
  target_aggregation: mean
```

```yaml
# ── Single-file CSV multi-target (long layout) ───────────────────────────────
# Specify target as a YAML list — one column name (or position) per target.
dataset:
  dataset_name: my_multi_csv
  training_path: ./datasets/train.csv
  csv_layout: long
  sensors_to_use:
    - acc_x
    - acc_y
  target:
    - temp      # first target  → y[:, 0]
    - pressure  # second target → y[:, 1]

preprocessing:
  window_length: 200
  overlap: 0.5
  target_aggregation: mean
```

**What changes at runtime:**

| Aspect | Single-target | Multi-target |
|---|---|---|
| Model output size | 1 | `n_targets` |
| Metrics reported | Overall MAE / RMSE / R² | Overall + per-target |
| Scatter plots saved | 1 PNG | 1 PNG per target |
| ONNX output shape | `[1, 1]` | `[1, n_targets]` |

**Model compatibility** — the trainer configures the output dimension from the targets. See the [models guide](models.md#multi-target-models), and validate the chosen architecture on your intended target.

---

## 5. Preprocessing

Both Monash and external datasets share the same preprocessing flags:

```yaml
preprocessing:
  standardization: true   # recommended; the parser default is false
  apply_fft: false        # default
  # --- Windowing (optional) ---
  window_length: null     # set to a positive integer to enable windowing
  overlap: 0.0            # overlap fraction in [0.0, 1.0): 0.0 = no overlap, 0.5 = 50% overlap
  target_aggregation: last    # how to reduce the target within each window: mean | min | max | last
  # --- Multi-rate CSV alignment (optional) ---
  resampling_interpolation: null  # null | linear | zero_order_hold
```

**`standardization`**
- Computed from the training split only (no data leakage).
- Applied identically to all other splits.
- Disabling is rarely needed unless data is already normalized.

**`apply_fft`**
- Applies `np.abs(np.fft.rfft(X, axis=-1))` along the time axis, then keeps only the
  first `model.input_shape`'s last-dimension worth of frequency bins (dropping the
  rest, including the Nyquist bin).
- If `model.input_shape` isn't known yet (e.g. training with an auto-inferred input
  shape), the full `rfft` output is kept instead.
- The raw window must be long enough to produce at least `seq_len` bins:
  `rfft` of a window of length `L` produces `L // 2 + 1` bins, so `L` must be
  `>= 2 * seq_len - 1`.

**`window_length`** *(default: disabled)*
- Slides a fixed-size window over each time series to produce fixed-length samples.
- Works on both continuous `(T, C)` data (from CSV imports) and pre-windowed `(N, C, L)` NPZ data.
- Incomplete final windows are **dropped** (no padding).
- Applied to all splits before auto-split carve-out, so split sample counts are based on the windowed data.
- An `[INFO]` message is printed when `window_length` exceeds the original sequence length or when incomplete tail timesteps are dropped.

**`overlap`** *(default: `0.0`)*
- Controls the fraction of each window that overlaps with the next, in the range `[0.0, 1.0)`.
- `0.0` → stride = `window_length` (no overlap, non-overlapping windows).
- `0.5` → 50% overlap (stride = `window_length // 2`).
- Values close to `1.0` → stride approaches 1 (maximum overlap, large sample count).
- Stride formula: `stride = max(1, round(window_length * (1 - overlap)))`.

**`target_aggregation`** *(default: `mean`)*
- When the target is a time series aligned with the window (e.g. from CSV imports), each window's target is reduced to a scalar by this method.
- Supported values: `mean`, `min`, `max`, `last`.
  - `mean` — arithmetic mean over the window (default).
  - `min` / `max` — extreme value within the window.
  - `last` — value at the **final timestep** of the window. Use this for *online estimation* tasks where the label is the state at the current instant (e.g. motor temperature at the end of a 16-second observation window).
- For scalar targets on pre-windowed NPZ data, the target is already one value per sample and this setting has no effect.

**`resampling_interpolation`** *(default: `null`)*
- When loading multiple CSV files with **different sampling rates**, set this key to automatically upsample lower-frequency signals to match the highest-frequency signal's time grid.
- Signals are trimmed to the **intersection** of all time ranges to avoid extrapolation at boundaries.
- `linear` — standard linear interpolation (`numpy.interp` per channel).
- `zero_order_hold` — staircase (nearest previous sample) interpolation, suitable for sensors that hold their last measurement.
- `null` (default) — all CSV files must have the **same number of rows**; a `ValueError` is raised if they differ.
- An `[INFO]` line is printed for each file that is resampled, showing original and final timestep counts.
- Only applies to the [DatasetFactory multi-file format](#36-datasetfactory-csv-multi-file-format) (one file per sensor). Single-file CSV rows are already aligned by construction, and NPZ files are pre-windowed, so neither is affected.

> **Important:** Preprocessing settings must be **identical** across training, evaluation, quantization, prediction, and benchmarking runs.

---

## 6. Best Practices

- Use a fixed `seed` for reproducible splits.
- Keep the test set fully isolated from training and quantization.
- Ensure `X` dtype is `float32` before saving NPZ files.
- For NaN-heavy Monash datasets, verify the dropped-sample count in the logs.
- When using FFT, update `model.input_shape` to the new sequence length.
- Aim for at least 200 calibration samples when quantizing.

---

## 7. Troubleshooting

| Issue | Likely Cause | Action |
|---|---|---|
| Dataset not found on disk | Monash name typo or missing cache | Check spelling against the catalogue in §2.1 |
| All samples dropped | All rows contain NaN | Inspect the NPZ file with `np.load` |
| Shape mismatch at training | Wrong NPZ array order or shape | Ensure X is first, y is second; check shapes |
| `Target/Feature column not found` (CSV) | Name in `sensors_to_use`/`target`/`target_name` doesn't match the CSV header | Check spelling against the printed list of available columns |
| `csv_layout: wide` requires `reshape_pattern` | No `dataset.reshape_pattern` set for a `wide`-layout file | Add a pattern — see [§3.5.2](#35-single-file-csv-format), e.g. `"n (v t) -> n v t"` |
| `Unable to apply reshape_pattern` | Pattern/axes don't match the row's actual length | Check `reshape_axes` values and the row length printed in the error |
| Model trains but never converges (wide CSV) | `reshape_pattern` output axis order is `(seq_len, n_variables)` instead of `(n_variables, seq_len)` | tsai-native models need variables before time — see [§3.5.2](#35-single-file-csv-format) |
| Quantization quality drop | Non-representative calibration set | Use more diverse samples, avoid outliers |
| Wrong ONNX output shape | Multi-target but single-target model | Use a `*Plus` architecture |
| `input_shape`'s last dim exceeds available FFT bins | Raw window too short for the requested `seq_len` | Increase `preprocessing.window_length` (or `dataset.reshape_axes`' time dimension) so `window_length // 2 + 1 >= seq_len` |

---

## 8. Reading Pipeline Logs

The pipeline prints a loading summary on every run. Use it to confirm detected shapes and split sizes:

```text
[INFO] : Dataset id: FloodModeling1
[INFO] : Dataset root: ./datasets/FloodModeling1
[INFO] : Using local dataset.
[INFO] : Raw X shape: (673, 1, 266), y shape: (673,)
[INFO] : Applying dataset-level standardization (domain=time).
[INFO] : Standardization stats (time): mean=0.031442, std=0.982341
[INFO] : Split `train` sample count: 538
[INFO] : Split `valid` sample count: 135
[INFO] : DataLoader `train` batches: 9
[INFO] : DataLoader `valid` batches: 3
```

Use this output to:
- Confirm the detected `X shape` and derive `model.input_shape` for ONNX export.
- Verify that sample counts and splits match your expectations.
- Detect unexpected NaN removal.

---

## 9. Reproducing the Electric Motor Temperature Dataset

This section documents the exact feature-engineering pipeline used to produce the NPZ splits
consumed by the pretrained Electric Motor Temperature (PMSM) models published in the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models)
(fcnplus, fcnplusres, fcnplusres64, inceptiontime, inceptiontime16, rescnn, xcm).

**PMSM Motor Temperature** — public dataset by Wilhelm Kirchgässner, Oliver Wallscheid and Joachim Böcker.

| Property | Value |
|---|---|
| Source | [Kaggle: Electric Motor Temperature](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature) |
| Reference paper | W. Kirchgässner, O. Wallscheid, J. Böcker, *"Estimating electric motor temperatures with deep residual machine learning"*, IEEE Trans. Power Electron., 36(7):7480–7494, 2021. [doi:10.1109/TPEL.2020.3045596](https://doi.org/10.1109/TPEL.2020.3045596) |
| License | CC0 1.0 Public Domain |
| Raw file | `measures_v2.csv` — 40 drive profiles recorded on a PMSM testbench, sampled at 2 Hz |

**Data splits**

| Split | Profiles | Windows (stride = 32) | Notes |
|---|---|---|---|
| Training | 16 | 24,848 | Used for weight updates and feature standardization statistics |
| Validation | 5 | 5,032 | Used for early stopping |
| **Test** | **19** | **11,677** | **Held-out profiles {10–19, 70–76, 78, 79} — unseen during training** |
| Quantization | — | 4,969 | Drawn from the training split; representative data for PTQ calibration |

**Feature engineering — 50-channel DeepPMSM EWMA feature set**

Each of the 10 base electrical signals is replicated at 5 Exponentially Weighted Moving Average (EWMA) half-life scales, yielding **50 channels** in total.

| Feature | Symbol | Description |
|---|---|---|
| Ambient temperature | `ambient` | Motor-housing ambient temperature (°C) |
| Coolant temperature | `coolant` | Water-glycol coolant temperature (°C) |
| d-axis voltage | `u_d` | Rotor-frame d-axis voltage (V) |
| q-axis voltage | `u_q` | Rotor-frame q-axis voltage (V) |
| Motor speed | `motor_speed` | Rotor angular speed (rad/s) |
| d-axis current | `i_d` | Rotor-frame d-axis current (A) |
| q-axis current | `i_q` | Rotor-frame q-axis current (A) |
| Current magnitude | `i_s` | √(i_d² + i_q²) |
| Voltage magnitude | `u_s` | √(u_d² + u_q²) |
| Electrical power | `P_el` | u_d·i_d + u_q·i_q (W) |

EWMA half-life spans in samples (at 2 Hz): **0 (raw), 840, 1 320, 3 360, 6 360** — approximately **0 s, 420 s, 660 s, 1 680 s, 3 180 s**.

**Input window**

Each model input is a tensor shaped `[1, 50, 32]`: 50 feature channels × 32 consecutive timesteps (**16 s at 2 Hz**), extracted with a non-overlapping (tumbling) sliding window at stride 32. The regression target is the value at the **last** timestep of each window (online estimation, not forecasting).

**Target variables**

| Index | Variable | Description |
|---|---|---|
| 0 | `pm` | Permanent-magnet temperature (°C) |
| 1 | `stator_tooth` | Stator tooth temperature (°C) |
| 2 | `stator_yoke` | Stator yoke temperature (°C) |
| 3 | `stator_winding` | Stator winding temperature (°C) |

Single-target models predict `pm` only. Multi-target models predict all four simultaneously.

**Reproduction steps**

1. **Download** `measures_v2.csv` from [Kaggle](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature) (40 drive-cycle profiles, identified by the `profile_id` column).

2. **Profile split** — 19 profiles are permanently held out as the test set; the remaining 21 profiles are split 80/20 into train/validation with a fixed seed (`random_state=42`):

   | Split | Profile IDs | Count |
   |---|---|---|
   | Test (held out) | `{10-19, 70-76, 78, 79}` | 19 |
   | Train | random 80 % of the other 21 profiles, seed 42 | 16 |
   | Validation | random 20 % of the other 21 profiles, seed 42 | 5 |

3. **10 base channels** — 7 raw signals plus 3 physics-derived features (see the feature table above): `ambient`, `coolant`, `u_d`, `u_q`, `motor_speed`, `i_d`, `i_q`, `i_s`, `u_s`, `P_el`.

4. **EWMA expansion (40 more channels)** — each base channel is expanded at spans `[840, 1320, 3360, 6360]` samples, computed **per profile** (never across profile boundaries). Each profile is **pre-padded** with `max(spans) = 6360` rows before computing the EWMA so estimates are unbiased from the first real sample onward: `ambient`/`coolant` pre-padding rows are set to that profile's first measured value, all other channels pre-pad with 0. The padding rows are dropped after the EWMA is computed. 10 base + 4×10 EWMA = **50 channels**.

5. **Sliding window** — 32 consecutive timesteps (16 s @ 2 Hz), **stride 32** (non-overlapping/tumbling). The target is the value at the window's **last** timestep.

6. **Quantization split** — a random 20 % subset of the training windows (seed 42, minimum 256 windows), features only, for PTQ calibration.

7. **NPZ layout** expected by the pipeline: first array key `X` of shape `(n_windows, 50, 32)` float32, second key `y` of shape `(n_windows,)` for single-target or `(n_windows, 4)` for multi-target (target order `pm, stator_tooth, stator_yoke, stator_winding`); `quantization_data.npz` has `X` only.

Self-contained script reproducing the pipeline end to end (requires `pandas`, `numpy`, `scikit-learn`):

```python
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

SEED = 42
WINDOW, STRIDE = 32, 32
EWMA_SPANS = [840, 1320, 3360, 6360]
RAW = ["ambient", "coolant", "u_d", "u_q", "motor_speed", "i_d", "i_q"]
TARGETS = ["pm", "stator_tooth", "stator_yoke", "stator_winding"]
TEST_PROFILES = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 70, 71, 72, 73, 74, 75, 76, 78, 79}


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["i_s"] = np.sqrt(df["i_d"] ** 2 + df["i_q"] ** 2)
    df["u_s"] = np.sqrt(df["u_d"] ** 2 + df["u_q"] ** 2)
    df["P_el"] = df["i_d"] * df["u_d"] + df["i_q"] * df["u_q"]
    return df


def compute_ewma(feat_df: pd.DataFrame, spans: list[int]) -> pd.DataFrame:
    max_span = max(spans)
    pad = pd.DataFrame(np.zeros((max_span, len(feat_df.columns))), columns=feat_df.columns)
    for c in ("ambient", "coolant"):
        if c in feat_df.columns:
            pad[c] = float(feat_df.iloc[0][c])
    padded = pd.concat([pad, feat_df], ignore_index=True)
    parts = [padded.ewm(span=s).mean().rename(columns=lambda c: f"{c}_ewma_{s}") for s in spans]
    return pd.concat(parts, axis=1).astype(np.float32).iloc[max_span:].reset_index(drop=True)


def windows_for_profiles(df, profile_ids, feature_cols, target_cols):
    xs, ys = [], []
    for pid in sorted(profile_ids):
        p = df[df["profile_id"] == pid].reset_index(drop=True)
        if len(p) < WINDOW:
            continue
        feat = pd.concat([p[feature_cols], compute_ewma(p[feature_cols], EWMA_SPANS)], axis=1).values.astype(np.float32)
        target = p[target_cols].values
        if target.shape[1] == 1:
            target = target[:, 0]
        for s in range(0, len(feat) - WINDOW + 1, STRIDE):
            xs.append(feat[s:s + WINDOW].T)    # channels-first (tsai convention)
            ys.append(target[s + WINDOW - 1])  # target = last timestep of the window
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


df = pd.read_csv("measures_v2.csv")
df = add_engineered_features(df)
feature_cols = RAW + ["i_s", "u_s", "P_el"]  # 10 base channels -> 50 with EWMA

profiles = sorted(df["profile_id"].unique())
test_profiles = [p for p in profiles if p in TEST_PROFILES]
remaining = [p for p in profiles if p not in TEST_PROFILES]
train_profiles, val_profiles = train_test_split(remaining, test_size=0.20, random_state=SEED)

# Repeat for target_cols = ["pm"] (single) and TARGETS (multi), writing each to its
# own output folder since single- and multi-target npz files are not interchangeable.
for target_cols, tag in ([["pm"], "single"], [TARGETS, "multi"]):
    out = Path(f"datasets/ElectricMotorTemperature/{tag}")
    out.mkdir(parents=True, exist_ok=True)

    X_train, y_train = windows_for_profiles(df, train_profiles, feature_cols, target_cols)
    X_val,   y_val   = windows_for_profiles(df, val_profiles,   feature_cols, target_cols)
    X_test,  y_test  = windows_for_profiles(df, test_profiles,  feature_cols, target_cols)

    rng = np.random.default_rng(SEED)
    n_quant = max(256, int(len(X_train) * 0.20))
    quant_idx = rng.choice(len(X_train), size=n_quant, replace=False)

    np.savez(out / "training_data.npz",     X=X_train, y=y_train)
    np.savez(out / "validation_data.npz",   X=X_val,   y=y_val)
    np.savez(out / "test_data.npz",         X=X_test,  y=y_test)
    np.savez(out / "quantization_data.npz", X=X_train[quant_idx])
```

Point the single-target model configs (`dataset_name: electric_motor_temperature`) at
`datasets/ElectricMotorTemperature/single/`, and the multi-target configs
(`dataset_name: electric_motor_temperature_multi`) at
`datasets/ElectricMotorTemperature/multi/` — the two variants have different target shapes
and cannot share the same `.npz` files.
