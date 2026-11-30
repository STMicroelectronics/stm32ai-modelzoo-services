# Speech Enhancement datasets

This guide describes the dataset format expected by the speech enhancement model zoo, and how to configure the `dataset` section of the configuration file. It applies to the training, evaluation, and quantization services.

## Supported dataset format

By default, the model zoo expects datasets to be given in a format similar to the [CSTR VCTK + DEMAND](https://datashare.ed.ac.uk/handle/10283/2791) dataset, colloquially and henceforth referred to as the Valentini dataset.

This means that clean speech files and noisy speech files must be in separate folders, both with the same number of files. Corresponding files should be present in the same order in both folders, and ideally have the same filenames. Training and test sets must also be in different folders.

Your dataset must therefore comprise:

- A folder containing the clean training audio files.
- A folder containing the noisy training audio files. This folder must have the same number of files as the clean training folder.
- A folder containing the clean test audio files.
- A folder containing the noisy test audio files. This folder must have the same number of files as the clean test folder.

All audio files in a folder must share the same format. For example, do not mix .wav and .flac files in the same folder.

If you are using the Valentini dataset, all these conditions are already satisfied.

**Note:** In the Valentini dataset, the noisy audio clips in the test set have a slightly higher SNR (2.5 dB) than in the training set. Therefore, you will see better test metrics than validation metrics. This is expected.

## Download the Valentini dataset

Download the Valentini dataset from [https://datashare.ed.ac.uk/handle/10283/2791](https://datashare.ed.ac.uk/handle/10283/2791), then extract the archive to a folder of your choice on your machine.

## Dataset section

The `dataset` section and its attributes are shown in the YAML code below.

```yaml
dataset:
  dataset_name: valentini # Or "custom"
  root_folder: /local/datasets/Valentini # Root folder of the Valentini dataset. Only used if dataset_name is "valentini"
  n_speakers: 56 # For Valentini, 28 or 56 speaker dataset. Does nothing if dataset_name is "custom"
  file_extension: '.wav' # Extension of audio files. Valentini dataset uses .wav

  # For the following parameters, leave empty to include all samples.
  # You can set them to a specific n° of samples (integer),
  # or a fraction (float) of their respective sets.

  num_training_samples:  # N° of samples or fraction of training set to include in training set
  num_validation_samples: 100 # N° of samples or fraction of training set to include in validation set.
  num_test_samples:  # N° of samples or fraction of test set to include in test set
  shuffle: True # If True, training dataset is shuffled each epoch
  random_seed: 42 # Required. Seed used to split the training/validation sets and to sample clips, including the quantization set.

  # The following parameters are to be used for custom datasets.
  # You can leave them empty if dataset_name is "valentini", and the default paths will be used.
  clean_train_files_path:
  clean_test_files_path:
  noisy_train_files_path:
  noisy_test_files_path:
```

When a training is run, the training set is split in two to create a validation set. When an evaluation is run, the test set is used. Evaluation does not run if no test set is provided. The Valentini dataset includes a test set.

The `num_validation_samples` attribute specifies the size of the validation set taken from the training set. You can provide either a fraction, or a specific number of samples. The default value is 100, meaning that 100 samples are used to create the validation set. The `random_seed` attribute specifies the seed value used to randomly shuffle the dataset files before splitting them. It is required.

The `num_training_samples` and `num_test_samples` attributes allow you to train and evaluate models, respectively, on a portion of your training or test set.

- `dataset_name`: *string*, name of the dataset. Must be one of `valentini` or `custom`.
- `root_folder`: *string*, only used if `dataset_name` is `valentini`. Path to the root folder of the Valentini dataset.
- `n_speakers`: *int*, only used if `dataset_name` is `valentini`. Must be 28 or 56. Specifies whether the 28-speaker or the 56-speaker set should be used.
- `file_extension`: *string*, extension of the audio files.
- `num_training_samples`: *int* or *float*, number of training samples to use. If left empty, the whole training set is used. If a float is given, a fraction of the training set is used.
- `num_validation_samples`: *int* or *float*, number of validation samples to take from the training set. If a float is given, a fraction of the training set is used.
- `num_test_samples`: *int* or *float*, number of test samples to use. If left empty, the whole test set is used. If a float is given, a fraction of the test set is used.
- `shuffle`: *bool*, if True, the training set is shuffled between epochs.
- `random_seed`: *int*, required. Seed used to split the training set into training and validation sets, and to subsample the training, test, or quantization set if needed.

**The following parameters are only used for custom datasets, that is, if `dataset_name` is `custom`. They are ignored if `dataset_name` is `valentini`. Leave them empty if using the Valentini dataset.**

- `clean_train_files_path`: *string*, path to the folder containing clean training audio samples.
- `clean_test_files_path`: *string*, path to the folder containing clean test audio samples.
- `noisy_train_files_path`: *string*, path to the folder containing noisy training audio samples.
- `noisy_test_files_path`: *string*, path to the folder containing noisy test audio samples.

## Data required by each service

- **Training**: the clean and noisy training sets. The validation set is taken from the training set. Chains that include an evaluation also need the test set.
- **Evaluation**: only the clean and noisy test sets are needed. Training audio files can optionally be provided, but they are ignored for evaluation. If using a custom dataset, you only need to provide `clean_test_files_path` and `noisy_test_files_path`.
- **Quantization**: only the noisy training audio files are needed, as the quantization set is sampled from them. Clean audio files are not used. If using a custom dataset, you only need to provide `noisy_train_files_path`. You can also use a separate quantization set, as described in the [quantization guide](quantization.md).
