# Gaze Estimation datasets

Gaze estimation uses the PyTorch ETH-XGaze dataset loader. Training, evaluation, and calibration read preprocessed face images from HDF5 files. Prediction reads previously cropped face images from an image directory; see [prediction](prediction.md).

## 1. Prepare the ETH-XGaze dataset

Obtain the preprocessed dataset using the instructions in the [official ETH-XGaze repository](https://github.com/xucong-zhang/ETH-XGaze). Prepare the data before launching the services; the gaze-estimation loader does not download or normalize raw camera images for you.

Follow the dataset provider's access and license conditions; the services software license does not grant rights to the face images. The official repository provides preprocessing and evaluation references, not an automatic download performed by this service.

The dataset root should contain the split directories used by your configuration:

```text
xgaze_224/
├── train/
│   ├── subject0000.h5
│   └── ...
├── val/
│   └── ...
├── test/
│   └── ...
├── test_person_specific/
│   └── ...
└── train_test_split.json    # Optional subject-file selection
```

Only the splits needed by the selected service must be present. Set `dataset.data_dir` to this root, not to a split directory.

Each HDF5 file contains the following data:

| Key | Content |
| --- | --- |
| `face_patch` | Required face images with shape `(N, H, W, 3)`, stored as uint8 BGR. The loader converts them to RGB. |
| `face_gaze` | Training and validation labels with shape `(N, 2)`: **pitch, yaw in radians**. |
| `face_head_pose` | Optional head-pose data. The registered gaze models take only an image input. |
| `cam_index`, `frame_index` | Optional sample metadata; each must contain the same number of samples as `face_patch`. |

The presence of gaze and head-pose data must be consistent across files in a split. For official test evaluation, the loader uses the released external reference labels described below, including when HDF5 gaze labels are present.

If `train_test_split.json` exists, each split entry lists the HDF5 filenames to load, in the required order. Otherwise, all HDF5 files in the split are loaded in sorted filename order. Referenced files must exist, and filenames must not be duplicated. The within-dataset test references must correspond to that file order and HDF5 row order.

## 2. Configure training and validation data

```yaml
dataset:
  dataset_name: ethxgaze
  data_dir: /path/to/xgaze_224
  train_split: train
  val_split: val
  workers: 8
  worker_seeding: all
  pin_mem: true
  use_multi_epochs_loader: false
```

`train_split` and `val_split` select subdirectories under `data_dir`; their defaults are `train` and `val`. Both must contain labeled data. There is no automatic train/validation partitioning. Training batches are shuffled and the incomplete last batch is dropped, so the training split must be large enough for the configured batch size. Validation retains the last partial batch.

`workers` controls data-loading processes; set it to `0` to load in the main process. `pin_mem` controls pinned host memory. `worker_seeding` configures training loader worker seeding. `use_multi_epochs_loader` enables the multi-epoch training loader.

## 3. Configure evaluation (test) data

```yaml
dataset:
  dataset_name: ethxgaze
  data_dir: /path/to/xgaze_224
  test_split: test
  reference_path: /path/to/ETH-XGaze
  workers: 8
  pin_mem: false
```

Supported values for `test_split` are:

| Split | Ground truth |
| --- | --- |
| `val` | Embedded `face_gaze` labels in the validation HDF5 files; no external reference directory is needed. |
| `test` | Within-dataset labels from the official repository. |
| `test_person_specific` | Indexed person-specific test labels from the official repository. Only referenced HDF5 rows are evaluated. |

For the two official test splits, `reference_path` must point to the **official repository root**, containing:

```text
ETH-XGaze/
├── evaluation_test_set_within_dataset_setting/
│   └── ref/reference_within/within_test_labels.txt
└── evaluation_test_set_person_specific_setting/
    └── ref/reference_specific/subjectXXXX_test.txt
```

The within-dataset file contains comma-separated pitch/yaw pairs, one per selected test sample. Person-specific files contain whitespace-separated HDF5 row index, pitch, and yaw columns. Indices must be unique integers within the corresponding subject file's bounds. The loader checks reference formats, finite values, and sample counts.

Selecting `test_person_specific` selects held-out reference rows; it does not perform person-specific model adaptation. See [evaluation](evaluation.md) for the reported metrics and aggregation.

## 4. Configure calibration data

```yaml
dataset:
  dataset_name: ethxgaze
  quantization_path: /path/to/xgaze_224
  train_split: train
  quantization_split: 0.001
  quantization_max_samples: 2048
  seed: 42
  workers: 4
  pin_mem: false
```

`quantization_path` is an independent HDF5 root containing the selected `train_split` directory. If omitted, calibration uses `data_dir`. Labels are not needed for calibration.

`quantization_split` is a fraction in `(0, 1]` of the available calibration samples. The optional positive integer `quantization_max_samples` caps that selection. At least one sample is selected, and selection is reproducible using the nonnegative integer `dataset.seed`. Set the fraction explicitly rather than relying on a default. Official `test` and `test_person_specific` splits are rejected as calibration sources.

See [quantization](quantization.md) for the complete workflow.

## 5. Apply preprocessing

Use the same preprocessing for training, calibration, evaluation, and prediction:

```yaml
preprocessing:
  rescaling: {scale: 1/255, offset: 0}
  resizing: {interpolation: bilinear, aspect_ratio: fit}
  color_mode: rgb
  normalization:
    mean: [0.485, 0.456, 0.406]
    std: [0.229, 0.224, 0.225]
```

The implemented PyTorch transforms resize bilinearly to `model.input_shape`, convert RGB images to tensors in `[0, 1]`, and normalize each channel with `(value - mean) / std`. The listed mean and standard deviation are the defaults. Each list must contain three values, and standard deviations must be positive.

The parser requires numerical `rescaling.scale` and `rescaling.offset`, but these fields do not replace the tensor conversion and normalization in the gaze transforms. Likewise, the gaze transforms use bilinear resizing; changing the generic interpolation field does not select another transform. Keep the settings above and match the normalization used to train your model.