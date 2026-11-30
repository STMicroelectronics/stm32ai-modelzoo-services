# Arc Fault Detection (AFD) datasets

This document describes the datasets used for training, validating, and testing Arc Fault Detection models. Supply paths to individual CSV files. If a CSV is missing, the loader can extract it from a ZIP file named after its parent directory: for example, `datasets/afd_test_bench/train.csv` can be extracted from `datasets/afd_test_bench.zip` when the archive contains `train.csv` at its root. Set the CSV path in the configuration, not the ZIP path.

## 1. Dataset Structure and Files

The reference configuration uses `arc_fault_detection/datasets/afd_test_bench/`. Your own CSV files may be stored elsewhere.

- **Arc_and_Normal_train.csv**: Training set, contains both Arc and Normal samples.
- **Arc_and_Normal_val.csv**: Validation set, contains both Arc and Normal samples.
- **Arc_and_Normal_test.csv**: Test set, contains both Arc and Normal samples.
- **20Arc_20Normal_predict.csv**: For prediction or demo purposes, contains a mix of Arc and Normal samples.

## 2. Data Format

- Each CSV row is one waveform capture:  
  `[feature_1, feature_2, ..., feature_N, label]`
- Features: Raw time-domain samples or derived features.
- Label:  
  - `0` = Normal  
  - `1` = Arc
- `num_classes` is **not** a value you set directly. It is computed automatically as `len(dataset.class_names)` (which must list at least 2 classes). With the default `class_names: [normal, arc]`, `num_classes` is always `2`.
- Prediction CSVs contain features only, without the final label column. The prediction loader treats every column as an input sample.

### How rows map to `model.input_shape`

The raw CSV itself has no `n_channels` dimension: it is just a 2D table of `n_rows` rows × (`seq_length` feature columns + 1 label column), where each row is one independent waveform capture (see [Data Format](#2-data-format) above). `n_channels` is not read from the CSV at all — it comes purely from `model.input_shape[0]` in your YAML, and only determines how the loader groups rows together **after** loading, to build the 3D tensors `(n_channels, seq_len, 1)` that AFD models expect.

- The loader initially groups CSV rows into consecutive, non-overlapping blocks of `n_channels` rows **in file order**, so row order matters for explicit split files. Each block becomes one model input of shape `(n_channels, seq_len, 1)`. Automatic splitting subsequently separates and shuffles individual rows before regrouping them.
- Because grouping is positional, if your data represents multiple simultaneous channels/sensors for the same event, make sure those rows are stored adjacently and in a consistent order (e.g. rows 0-3 = the 4 channels of event 1, rows 4-7 = the 4 channels of event 2, etc.).
- The total row count must be a multiple of `n_channels`. If it isn't, the extra trailing rows that don't complete a full group are dropped (a `[WARNING]` is printed) — this can lose data, so it's best to make your CSV row count an exact multiple of `n_channels` up front.
- The model does **not** output a single prediction per block: it outputs one prediction per row/channel within the block (output shape `(batch, n_channels, num_classes)`). Labels are reshaped the same way (`(n_groups, n_channels)`), so each row keeps its own label — grouping only affects how rows are batched together for training, not how they are classified.

## 3. Splitting Strategy

- **Train / Validation / Test**: if you don't provide `validation_path`/`test_path`, the pipeline defaults `dataset.validation_split` and `dataset.test_split` to **0.2 (20%) each** when left blank in the YAML. These splits are applied **sequentially, not in parallel**: validation is split off first (20% of the full training set), then test is split off from what remains (20% of the remaining 80%, i.e. 16% of the original set) — so the effective default breakdown is **≈64% train / 20% validation / 16% test**, not an even 60/20/20.
- Splits are stratified (per row) to preserve class balance, then regrouped into blocks of `n_channels` rows (see [Data Format](#2-data-format)).
- Do not mix test data into training or quantization.
- Automatic row-level splitting can separate related channels or recordings and regroup them with unrelated rows. If these relationships matter, create explicit train, validation, and test CSVs by event or session before running the service.

**Automatic split (precedence rules):**
- If `validation_path` is provided, it is used as-is and `validation_split` is ignored.
- If `validation_path` is **not** provided, the training set is split according to `validation_split` (default `0.2`).
- If `test_path` is provided, it is used as-is and `test_split` is ignored.
- If `test_path` is **not** provided, the (post-validation-split) training set is split according to `test_split` (default `0.2`).
- In short: explicit `*_path` values always take priority over `*_split` values, and `*_split` values only ever apply when the matching `*_path` is left blank.

## 4. Preprocessing

- Downsampling, normalization, and the time-domain/frequency-domain switch are configurable in your YAML config.
- Example for a frequency-domain model such as `st_conv_freq`, as used in the reference quantization and prediction configurations:
  ```yaml
  preprocessing:
    downsampling: False
    normalization: True
    time_domain: False
  ```
- Preprocessing must be consistent across training, evaluation, quantization, prediction, and benchmarking.
- With `normalization: True`, the loader computes statistics from the complete `training_path` before creating automatic splits. Use explicitly separated CSV files if validation and test samples must not contribute to those statistics, and provide the same training CSV in later runs.

## 5. Representative Set for Quantization

- If `quantization_path` is not provided, the training dataset is used. If it is provided, that CSV is used instead.
- **Default when left blank**: `quantization_split` defaults to `1.0`, meaning **the entire training set** is used for calibration if you don't set `quantization_path` or a smaller `quantization_split` explicitly.
- `quantization_split` takes a fraction of batches, not a stratified sample of individual rows. A small fraction can select zero batches; check the selected data and class balance.
- Aim for 200–1000 diverse samples for int8 calibration — set `quantization_split` to a smaller fraction (or provide a dedicated `quantization_path`) if your training set is much larger than that, to keep quantization fast.
- Do not use test data for quantization.

## 6. Quality Checks

- No NaN or Inf values.
- Consistent row length.
- Labels only in `{0, 1}`.
- Visualize and compare Arc vs Normal waveforms.

## 7. Best Practices

- Use a fixed random seed for reproducible splits.
- Keep the test set fully isolated.
- Document any preprocessing changes.
- Maintain a validation set to monitor overfitting.

## 8. Troubleshooting

| Issue                        | Likely Cause                        | Action                                 |
|------------------------------|-------------------------------------|----------------------------------------|
| Arc recall drop              | Arc class underrepresented          | Add Arc samples    |
| Overfitting                  | Small or non-representative training set    | Collect more data, regularize          |
| Quantization accuracy loss   | non-representative dataset (too small, with outliers, ...)      | diversity of set avoiding non representative data     |
| CSV read errors              | Format or encoding mismatch         | Check delimiter, encoding, headers     |
| Model shape mismatch         | Variable or short sequence length            | check downsampling                    |
