# Time Series Classification datasets

The classification pipeline accepts built-in tsai UCR/UEA archive datasets and custom datasets in NPZ or CSV format. A sample is represented as `(channels, sequence_length)`; a batch has shape `(samples, channels, sequence_length)`.

## 1. UCR/UEA datasets

Set `dataset.dataset_name` to a supported archive dataset name, for example `ECG200`, `BasicMotions`, or `NATOPS`. The dataset is loaded from `dataset.dataset_path` or downloaded when it is not cached.

### 1.1 NATOPS

NATOPS is a six-class multivariate UEA dataset. Each sample has 24 channels and 51 time steps, so its input shape is `(24, 51)`, or `[1, 24, 51]` with the batch dimension.

```yaml
dataset:
  dataset_name: NATOPS
  dataset_path: ./datasets
  validation_split: 0.2
  class_names:
    - I have command
    - All clear
    - Not clear
    - Spread wings
    - Fold wings
    - Lock wings
```

These class names map the dataset's numeric labels in their original order. The same order is listed in [`datasets/labels_natops.txt`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/datasets/labels_natops.txt).

## 2. NPZ files

Provide a separate `.npz` file for each available split. The archive must contain an `X` feature array and, for labelled splits, a `y` label array. The arrays can be named case-insensitively; if named differently, the first array is treated as features and the second as labels.

- `X`: `(N, C, L)`, or `(N, L)` for univariate data.
- `y`: one integer or string class label per sample. Prediction data may omit labels.

```yaml
dataset:
  dataset_name: my_dataset
  training_path: ./datasets/my_dataset/train.npz
  validation_path: ./datasets/my_dataset/validation.npz
  test_path: ./datasets/my_dataset/test.npz
  class_names: [class_a, class_b, class_c]
```

## 3. CSV files

Use CSV files to provide your own data without converting it to NPZ or using a UCR/UEA dataset name. Point each split path (`training_path`, `validation_path`, `test_path`, `quantization_path`, `prediction_path`) to its own `.csv` file; the format is detected from the file extension. A typical setup is one `train.csv` and one `test.csv`, each containing the samples of all classes, with the label in the last column. This is the default, so `dataset.target` does not need to be set.

### 3.1 File layout

Each CSV file must follow these rules:

- **One sample per row.** A row holds one complete time series, not one time step. Rows of all classes can be mixed in the same file, in any order.
- **One label column, preferably the last one.** By default, the last column is the label. If the label is in another column, set `dataset.target` to its zero-based position, for example `target: 0` for the first column, or to its name if the file has a header row. Negative positions count from the end.
- **Feature columns.** All other columns are the flattened time-series values. They must be numeric, and every row must have the same number of columns.
- **Header row (optional).** A first row containing non-numeric feature cells is detected automatically as a header and skipped. Column names are free.
- **Labels.** Labels can be strings, such as `Kettle`, or integers. Each label must match one of `dataset.class_names`.
- **Same layout in every split.** All CSV files of a run must use the same label column, feature order, and number of features.

A sample with `C` channels and `L` time steps is written as `C * L` feature values plus the label.

### 3.2 Order the feature columns

For a univariate series (`C = 1`), write the `L` values in time order. No reshape setting is needed: the default reshape produces samples of shape `(1, L)`.

For a multichannel series, choose one of two flattening orders and set the matching `dataset.reshape_pattern` and `dataset.reshape_axes`:

| Flattening order | Feature columns | Configuration |
|:--|:--|:--|
| Channel-major | All `L` time steps of channel 1, then all `L` time steps of channel 2, through channel `C` | `reshape_pattern: "n (c t) -> n c t"`, `reshape_axes: {c: C}` |
| Time-major | All `C` channels at time 1, then all `C` channels at time 2, through time `L` | `reshape_pattern: "n (t c) -> n c t"`, `reshape_axes: {t: L, c: C}` |

The model input shape `[1, C, L]` includes a batch dimension; it is not part of the CSV row.

### 3.3 Examples

The following are layout diagrams, not literal CSV values: position tokens show the channel/time represented by each column, and `...` represents omitted numeric columns.

One-channel Home Devices sample `(1, 720)`: 720 features in time order.

```text
feature_0000,feature_0001,...,feature_0719,label
ch1_t1,ch1_t2,...,ch1_t720,Kettle
ch1_t1,ch1_t2,...,ch1_t720,Toaster
```

```yaml
dataset:
  dataset_name: my_home_devices
  training_path: /path/to/train.csv
  test_path: /path/to/test.csv
  class_names: [Kettle, Toaster, Washing Machine, Tumbler, Dishwasher, Fridge/Freezer]
```

Multichannel NATOPS sample `(24, 51)`, flattened channel-major: 1,224 features, where `feature_0000` is channel 1/time 1, `feature_0050` is channel 1/time 51, and `feature_0051` is channel 2/time 1.

```text
feature_0000,...,feature_0050,feature_0051,...,feature_1223,label
ch1_t1,...,ch1_t51,ch2_t1,...,ch24_t51,"I have command"
ch1_t1,...,ch1_t51,ch2_t1,...,ch24_t51,"All clear"
```

```yaml
dataset:
  dataset_name: my_natops
  training_path: /path/to/train.csv
  test_path: /path/to/test.csv
  reshape_pattern: "n (c t) -> n c t"
  reshape_axes:
    c: 24
  class_names: [I have command, All clear, Not clear, Spread wings, Fold wings, Lock wings]
```

Quote labels that contain commas, following the standard CSV convention.

### 3.4 Prediction files without labels

`dataset.target` applies to every CSV file in a run. For a prediction file without a label column, set `target: null`; this works when the other splits of the run, such as the training file used to compute standardization statistics, are NPZ files. If the run also reads labelled CSV files, keep a label column in the prediction file instead. Each value must be one of `dataset.class_names`; if the true classes are unknown, the reported metrics are not meaningful and only the predictions should be used.

### 3.5 Common errors

- *Label column not found*: `dataset.target` is a column name that is missing from the header row.
- *Non-numeric feature values or inconsistent number of columns*: a feature cell is empty or not a number, or rows have different lengths. This also happens when the label is not in the last column and `dataset.target` is not set, because the label is then read as a feature.
- *Cannot reshape the feature columns*: the number of features is not `C * L` for the `reshape_pattern` and `reshape_axes` you set.
- *Labels that are not in the class list*: a label value is spelled differently from `dataset.class_names`; matching is case-sensitive.
## 4. Class names and splits

For a custom labelled dataset, set `dataset.class_names` explicitly. Its order defines the model output indices: output index 0 corresponds to the first name, output index 1 to the second, and so on. Use the same class order for training, evaluation, quantization, and prediction. Alternatively, set `dataset.classes_file_path` to a text file with one class name per line; `class_names` takes precedence when both are set. If neither is provided, labels are inferred from the labelled data.

If `validation_path` is empty, `validation_split` (default `0.2`) carves a stratified validation split from the training data. If `test_path` is empty, `test_split` (default `0.2`) of the remaining training data is carved as a stratified test split. Splits are made on whole samples before windowing, so windows from one series never cross split boundaries.

## 5. Example dataset: Home Devices

The repository includes a generator for a six-class appliance dataset assembled from the official train and test splits of three UCR datasets:

| UCR source | Retained classes |
|:--|:--|
| [SmallKitchenAppliances](https://www.timeseriesclassification.com/description.php?Dataset=SmallKitchenAppliances) | Kettle, Toaster |
| [LargeKitchenAppliances](https://www.timeseriesclassification.com/description.php?Dataset=LargeKitchenAppliances) | Washing Machine, Tumbler, Dishwasher |
| [RefrigerationDevices](https://www.timeseriesclassification.com/description.php?Dataset=RefrigerationDevices) | Fridge/Freezer |

Microwave, Refrigerator, and Upright Freezer are excluded. The resulting train and test splits each contain 750 samples (125 per class) of shape `(1, 720)`. Labels are appliance-name strings. For the archive citation, see [Dau et al. (2019)](https://doi.org/10.1109/JAS.2019.1911747).

Run the [generator](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/datasets/custom_home_devices/generate_custom_home_devices.py) from `time_series_classification/`:

```bash
python datasets/custom_home_devices/generate_custom_home_devices.py
```

It downloads the three UCR datasets to a temporary cache, then writes `train.npz`, `test.npz`, and `class_names.json` to `datasets/custom_home_devices/`. Use the class order from `class_names.json`, also listed in [`datasets/labels_custom_home_devices.txt`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/time_series_classification/datasets/labels_custom_home_devices.txt):

```yaml
dataset:
  dataset_name: custom_home_devices
  training_path: ./datasets/custom_home_devices/train.npz
  test_path: ./datasets/custom_home_devices/test.npz
  validation_split: 0.2
  class_names: [Kettle, Toaster, Washing Machine, Tumbler, Dishwasher, Fridge/Freezer]
```

With `validation_split: 0.2`, 150 training samples (25 per class) are used for validation and 600 for model fitting.
