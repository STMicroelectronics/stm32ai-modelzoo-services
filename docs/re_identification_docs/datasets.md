# Re-Identification (ReID) datasets

This guide describes the image-folder format used by ReID services and the `dataset` configuration options for training, validation, evaluation, quantization, and prediction.

## 1. Dataset format

Each set is a flat folder of images. The identity label is taken from each filename: everything before the first underscore is treated as the identity. No annotation or label files are used.

```text
datasets/
    reid_training/
        id1_1.jpg
        id1_2.jpg
        id2_1.jpg
        id2_2.jpg
    reid_test/
        query/
            id1_camA_001.jpg
            id2_camA_002.jpg
        gallery/
            id1_camB_003.jpg
            id2_camB_004.jpg
```

- **Images**: supported formats are `.jpg`, `.jpeg`, `.png`, `.bmp`, and `.gif`. Put images directly in each set folder; subfolders are not used.
- **Identity naming**: use the format `id_*`, where the identity is the part before the first underscore (for example, `id12_camA_0045.jpg` has identity `id12`). Identity labels should not contain underscores. Avoid spaces and special characters; use zero-padding (such as `00034`) if lexical ordering should match numeric ordering.
- **File naming**: the suffix after the first underscore can identify an image, camera, or timestamp. It must distinguish files with the same identity, for example `id12_camA_0045.jpg` and `id12_camB_0120.jpg`.
- **Query and gallery sets**: evaluation and prediction use separate query and gallery folders. Use the same identity naming convention in both folders; identities being searched for should be represented in the gallery. Typically, query and gallery images are captured from different views or cameras.
- **Labels**: do not create separate label files. The service derives identity labels from filenames. Quantization images also use this image-folder format.

## 2. The `dataset` section

```yaml
dataset:
    dataset_name: deepsportradar
    training_path: ./datasets/deepsportradar/reid_training
    validation_path:                     # Optional; otherwise split training_path
    validation_split: 0.2                # Used only when validation_path is not set
    test_query_path: ./datasets/deepsportradar/reid_test/query
    test_gallery_path: ./datasets/deepsportradar/reid_test/gallery
    quantization_path:                   # Optional; training images are used by default
    quantization_split: 1.0              # Fraction of quantization data to use
    prediction_query_path: ./datasets/deepsportradar/reid_test/query
    prediction_gallery_path: ./datasets/deepsportradar/reid_test/gallery
    check_image_files: false
    seed: 123
```

| Attribute | Description |
|---|---|
| `dataset_name` | Dataset identifier, for example `deepsportradar`. Used when selecting a pretrained checkpoint unless `model.pretrained_dataset_name` overrides it. |
| `dataset_subsetname` | Optional dataset subset identifier, if relevant to the selected model or checkpoint. |
| `training_path` | Flat folder of training images. Required for training modes. Identity labels are parsed from filenames. |
| `validation_path` | Optional flat folder of validation images. If omitted during training, the training set is split according to `validation_split`. |
| `validation_split` | Fraction of `training_path` reserved for validation when `validation_path` is not set. Must be greater than 0 and less than 1; defaults to `0.2`. |
| `test_query_path` | Query-image folder used for ReID evaluation. Configure it together with `test_gallery_path`. |
| `test_gallery_path` | Gallery-image folder used for ReID evaluation. Configure it together with `test_query_path`. |
| `quantization_path` | Optional folder of images used as calibration data for post-training quantization. If omitted, the training images are used when available; if no calibration dataset is available, quantization may use generated data. |
| `quantization_split` | Fraction of the quantization dataset used for calibration. Must be greater than 0 and at most 1; defaults to using the full dataset. |
| `prediction_query_path` | Query-image folder for the prediction service. Required for prediction. |
| `prediction_gallery_path` | Gallery-image folder for the prediction service. Required for prediction. |
| `check_image_files` | If `true`, checks that dataset images can be decoded when dataset integrity checks are performed. Defaults to `false`. |
| `seed` | Seed used when shuffling/splitting dataset samples. Defaults to `123`. |
| `class_names` | Not normally specified manually: identity names are discovered from filenames. The service derives class names from the first available training/validation folder, and test identities from the test query/gallery folders. |

### Dataset requirements by operation

- **Training**: provide `training_path`. Provide `validation_path` if you have a separate validation set; otherwise, the service creates one using `validation_split`.
- **Evaluation**: provide test query and gallery folders to compute ReID metrics on a test set. Evaluation can also use available training/validation data, depending on the configured service workflow.
- **Prediction**: provide both `prediction_query_path` and `prediction_gallery_path`.
- **Quantization**: `quantization_path` is optional; the training set is used when available. `quantization_split` controls how much of that data is used.
- **Benchmarking/deployment**: dataset folders are generally not required for these modes unless the specific workflow needs input or calibration data.

Keep the preprocessing configuration consistent with the model's expected input size and color format. See the [Models guide](models.md) for model input details and the [benchmarking guide](benchmarking.md) for checkpoint-based benchmarking configuration.
