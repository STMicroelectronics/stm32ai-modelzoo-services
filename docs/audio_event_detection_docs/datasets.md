# Audio Event Detection datasets

This page describes the dataset format expected by the audio event detection (AED) use case, the public datasets supported out of the box (ESC-10 and FSD50K), and the `dataset` and `dataset_specific` sections of the configuration file.

## 1. Supported dataset format

By default, the audio event detection use case expects datasets in ESC format, meaning the same format as the [ESC-50](https://github.com/karolpiczak/ESC-50) dataset.

Your dataset must be made of:

- A folder containing the audio files. All audio files must share the same format. For example, do not mix `.wav` and `.flac` files in the same folder.
- A `.csv` file with at least a `filename` column and a `category` column.
  - The `filename` column must contain the filenames of the audio files (with or without the file extension).
  - The `category` column must contain the label in string format.

For example, such a `.csv` file (with a single row here) would look like this:

| `filename` | `category` |
|:-----------|:-----------|
| '1-137-A-32.wav' | 'dog' |

The model zoo also supports specific datasets that are not provided in ESC format, such as FSD50K. For these datasets, scripts that convert them to the ESC format used by the model zoo are provided, so you do not need to do any of the work yourself.

## 2. ESC-10

ESC-10 is distributed as part of a larger dataset, ESC-50. You download the ESC-50 dataset, but only use the ESC-10 subset for training, evaluating or performing transfer learning on the models.

Download the latest dataset release from [https://github.com/karolpiczak/ESC-50#download](https://github.com/karolpiczak/ESC-50#download), then extract the archive to a folder of your choice.

ESC-10 is made of a `.csv` file containing filenames and labels, and a folder containing all the audio files. Set `dataset_name` to `esc10` and provide the path to the `.csv` file and to the audio directory in the configuration file:

```yaml
dataset:
  dataset_name: esc10
  class_names: ['dog', 'chainsaw', 'crackling_fire', 'helicopter', 'rain', 'crying_baby', 'clock_tick', 'sneezing', 'rooster', 'sea_waves']
  file_extension: '.wav'
  training_audio_path: ./datasets/ESC-50/audio
  training_csv_path: ./datasets/ESC-50/meta/esc50.csv
```

## 3. FSD50K

### 3.1 Download the dataset

Download the dataset from [https://zenodo.org/record/4060432](https://zenodo.org/record/4060432). The dataset is made of several archives. We suggest extracting them all in the same folder, for example `../datasets/FSD50K/`.

After extraction, you should end up with the following folders:

- `FSD50K.dev_audio`
- `FSD50K.doc`
- `FSD50K.eval_audio`
- `FSD50K.ground_truth`
- `FSD50K.metadata`

Strictly speaking, `FSD50K.metadata` and `FSD50K.doc` are unnecessary, so they can be deleted.

Next, download the AudioSet ontology JSON file from [https://github.com/audioset/ontology/blob/master/ontology.json](https://github.com/audioset/ontology/blob/master/ontology.json). Due to licensing concerns, this file cannot be provided directly in the model zoo, and you must download it yourself.

### 3.2 Set up the dataset-specific parameters

Set `dataset.dataset_name` to `fsd50k` in the configuration file, then fill in the `dataset_specific.fsd50k` section described in [Dataset-specific parameters](#5-dataset-specific-parameters). Do not forget to set the `audioset_ontology_path` attribute to the path where you downloaded the AudioSet ontology JSON file.

The regular `training_audio_path`, `training_csv_path`, `validation_audio_path`, `validation_csv_path` and `validation_split` attributes are unused when using FSD50K. Instead, the dev set is used as the training set, and the eval set as the validation set.

### 3.3 Dataset preprocessing

To make FSD50K compatible with the model zoo's expected dataset format, a few changes are made to the dataset. Notably, labels are **unsmeared**, and then converted to monolabel.

FSD50K comes with smeared labels. This means that some labels are added automatically. For example, any sample with the `Electric_guitar` label is automatically assigned the `Music` label. Unsmearing undoes this process, so only the `Electric_guitar` label would remain.

Then, multi-label samples are removed. You can choose whether this is done by toggling the `dataset_specific.fsd50k.only_keep_monolabel` parameter.

All this happens automatically if you set `dataset.dataset_name` to `fsd50k`.

## 4. Dataset section

The `dataset` section and its attributes are shown in the YAML code below. Detailed explanations of each parameter are provided at the end of this section.

```yaml
dataset:
  dataset_name: esc10 # Name of the dataset. Use 'esc10' for ESC-10, 'fsd50k' for FSD50K and 'custom' for any other dataset
  class_names: ['dog', 'chainsaw', 'crackling_fire', 'helicopter', 'rain', 'crying_baby', 'clock_tick', 'sneezing', 'rooster', 'sea_waves'] # Names of the classes to use when training your model. Or, use classes_file_path
  file_extension: '.wav' # File extension of the audio files
  training_audio_path: ./datasets/ESC-50/audio # Mandatory for training
  training_csv_path:   ./datasets/ESC-50/meta/esc50.csv # Mandatory for training

  validation_audio_path: # Optional
  validation_csv_path: # Optional
  validation_split: 0.2  # Optional, default value is 0.2

  quantization_audio_path: # Optional
  quantization_csv_path: # Optional
  quantization_split: 0.1 # Optional

  test_audio_path: # Optional
  test_csv_path: # Optional

  prediction_audio_path: # Only used by the prediction service

  use_garbage_class: False # See the "Out-of-distribution sample detection" section of the deployment guide
  n_samples_per_garbage_class: 2 # See the "Out-of-distribution sample detection" section of the deployment guide
  expand_last_dim: True # Set to True to make patches of shape (n_mels, n_frames, 1) instead of (n_mels, n_frames)
  seed: 120 # Optional, there is a default seed
  to_cache: True # Cache the resulting Tensorflow datasets
  shuffle: True # Shuffle the resulting Tensorflow datasets. Won't shuffle validation & test sets.
```

When running the `prediction`, `deployment` and `chain_qd` operation modes, you need to provide the names of the classes using the `class_names` attribute. For all the other modes, they can be inferred from the provided dataset (in which case they are all used), but it is still recommended to provide them yourself. If you only want to use a subset of the classes in your dataset, you have to provide the names of these classes in the `class_names` attribute. Alternatively, you can use the `classes_file_path` attribute pointing to a text file containing the class names.

The class names are sorted alphabetically before being used by the model zoo. If you use a model trained outside the zoo, this may cause the displayed classes to be wrong.

When a training is run, the training set is split in two to create a validation set if it is not provided. When a model accuracy evaluation is run, the test set is used if there is one, otherwise the validation set is used (either provided or generated by splitting the training set).

The `validation_split` attribute specifies the training/validation set size ratio to use when splitting the training set to create a validation set. The default value is 0.2, meaning that 20% of the training set is used to create the validation set. The `seed` attribute specifies the seed value to use for randomly shuffling the dataset file before splitting it.

The use of quantization datasets is covered in the [quantization guide](quantization.md).

- `dataset_name`: *string*, name of the dataset. Must be one of `esc10`, `fsd50k` or `custom`. Use `custom` if you are using a dataset that is not ESC-10 or FSD50K. If set to `fsd50k`, you must provide additional arguments in the `dataset_specific` section, see [Dataset-specific parameters](#5-dataset-specific-parameters).
- `class_names`: *list of strings*, names of the classes to use when training your model. Must have at least 2 classes. This can be a subset of the available classes.
- `classes_file_path`: *string*, path to a text file containing the class names. Can be used instead of `class_names`.
- `file_extension`: *string*, extension of the audio files. It is automatically appended to the end of the filenames contained in the `.csv` file if necessary when fetching the audio files.
- `training_audio_path`: *string*, path to the folder containing the audio clips for the training set. See [Supported dataset format](#1-supported-dataset-format) for details on the expected dataset format.
- `training_csv_path`: *string*, path to the `.csv` file containing filenames and labels for the training set. See [Supported dataset format](#1-supported-dataset-format) for details on the expected dataset format.
- `validation_audio_path`: *string*, path to the folder containing the audio clips for the validation set. Leave empty to use a subset of the training set as a validation set.
- `validation_csv_path`: *string*, path to the `.csv` file containing filenames and labels for the validation set. Leave empty to use a subset of the training set as a validation set.
- `validation_split`: *float*, fraction of the training set to use as validation set if the previous two parameters are left empty.
- `quantization_audio_path`: *string*, path to the folder containing the audio clips for the quantization set. Leave empty to use the training set as a quantization set.
- `quantization_csv_path`: *string*, path to the `.csv` file containing filenames and labels for the quantization set. Leave empty to use the training set as a quantization set.
- `quantization_split`: *float*, fraction of the quantization set (or of the training set, if no quantization set is provided) to use for quantization. Defaults to 1.0, meaning the whole set is used.
- `test_audio_path`: *string*, path to the folder containing the audio clips for the test set. Leave empty to only perform evaluation on the validation set.
- `test_csv_path`: *string*, path to the `.csv` file containing filenames and labels for the test set. Leave empty to only perform evaluation on the validation set.
- `prediction_audio_path`: *string*, path to the folder containing the audio files to make predictions on. Only used by the [prediction service](prediction.md).
- `use_garbage_class`: **(Experimental)** *boolean*, if set to True, any samples not belonging to the classes specified in `class_names` are lumped together in a new "Other" class, and the model is trained on the classes specified in `class_names` plus this new class.
  **WARNING**: this yields extremely poor results unless your dataset has a lot of classes, and you are using a small proportion of them in `class_names`. **If in doubt, set to False.**
  Mutually exclusive with `deployment.unknown_class_threshold`. For more details, see [Out-of-distribution sample detection](deployment.md#3-out-of-distribution-sample-detection).
- `n_samples_per_garbage_class`: **(Experimental)** *int*, number of samples of each unused class to lump into the "Other" class. Generally, when lumping all samples from all unused classes into the "Other" class, the resulting dataset is extremely unbalanced. If this parameter is not provided, the scripts try to infer a number that results in a dataset that is not too poorly balanced. For more details, see [Out-of-distribution sample detection](deployment.md#3-out-of-distribution-sample-detection).
- `expand_last_dim`: *boolean*, set to True to output patches of shape `(n_mels, n_frames, 1)` instead of `(n_mels, n_frames)`. Defaults to True. Some models, such as Yamnet or the MiniResNets, expect this input shape.
- `seed`: *int*, seed used to shuffle the dataset before splitting it. Defaults to 123.
- `to_cache`: *boolean*, cache the resulting TensorFlow datasets.
- `shuffle`: *boolean*, shuffle the resulting TensorFlow datasets. The validation and test sets are not shuffled.

## 5. Dataset-specific parameters

The model zoo provides support for some publicly available datasets. However, such datasets are rarely provided in the format expected by the model zoo. A collection of scripts formats these datasets for you. These scripts need a few parameters (such as the paths to various parts of the dataset), which are provided in the `dataset_specific` section of the configuration file. The parameters in this section are only used by the model zoo if the `dataset_name` attribute in the `dataset` section is set to a specific string (currently, only `fsd50k`).

Currently, only ESC-10 (which does not require any dataset-specific parameters) and FSD50K are supported. Thus, this section only covers parameters specific to FSD50K.

```yaml
dataset_specific:
  # Contains dataset-specific parameters.
  # Currently only supports fsd50k.
  # These parameters only need to be filled out IF the dataset name is set to 'fsd50k'
  fsd50k:
    csv_folder: ./datasets/FSD50K/FSD50K.ground_truth
    dev_audio_folder: ./datasets/FSD50K/FSD50K.dev_audio
    eval_audio_folder: ./datasets/FSD50K/FSD50K.eval_audio
    # Change this next line to the ontology path on your machine.
    # Download the ontology at https://github.com/audioset/ontology
    audioset_ontology_path: src/preprocessing/dataset_utils/fsd50k/audioset_ontology.json
    only_keep_monolabel: True
```

- `csv_folder`: *string*, folder where the dev and eval `.csv` files are located. The default name for this folder in the archives downloaded from Zenodo is `FSD50K.ground_truth`.
- `dev_audio_folder`: *string*, folder where the dev audio files are located. The default name for this folder in the archives downloaded from Zenodo is `FSD50K.dev_audio`.
- `eval_audio_folder`: *string*, folder where the eval audio files are located. The default name for this folder in the archives downloaded from Zenodo is `FSD50K.eval_audio`.
- `audioset_ontology_path`: *string*, path to the AudioSet ontology JSON file. Due to licensing issues, the file is NOT provided in the model zoo, but you can download it from [https://github.com/audioset/ontology/blob/master/ontology.json](https://github.com/audioset/ontology/blob/master/ontology.json).
- `only_keep_monolabel`: *boolean*, if set to True, discard all multi-label samples. These are a comparatively small proportion of all samples.

The `dataset_specific` section is not needed when running the `deployment` operation mode.
