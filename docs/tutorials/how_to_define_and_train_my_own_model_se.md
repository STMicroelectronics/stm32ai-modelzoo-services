# How to define and train a custom speech enhancement model

Speech Enhancement is torch-based and uses a custom module + factory pattern.

## Define my model

Edit:

- `speech_enhancement/pt/src/models/custom.py`

Implement your `nn.Module` class and keep/update the factory function:

- `get_custom(**kwargs)`

Here is a minimal example:

```python
import torch.nn as nn


class Custom(nn.Module):
  def __init__(self, in_channels: int = 257, hidden_dim: int = 256):
    super().__init__()
    self.net = nn.Sequential(
      nn.Conv1d(in_channels, hidden_dim, kernel_size=3, padding=1),
      nn.ReLU(inplace=True),
      nn.Conv1d(hidden_dim, in_channels, kernel_size=1),
      nn.Sigmoid(),
    )

  def forward(self, x):
    return self.net(x)


def get_custom(**kwargs):
  return Custom(**kwargs)
```


## YAML Configuration example:

```yaml
model:
  model_name: Custom
```


**Custom models are expected to process magnitude spectrogram tensors, so keep the input/output convention aligned with the training docs.**

To train the model, edit `user_config.yaml` and run `stm32ai_main.py`.

```yaml
general:
  project_name: speech_enhancement_custom
  logs_dir: logs
  saved_models_dir: saved_models
  global_seed: 123

operation_mode: training

model:
  model_name: Custom
  state_dict_path:

model_specific:
  in_channels: 257
  hidden_dim: 256

dataset:
  dataset_name: custom
  root_folder: ./datasets/my_speech_dataset
  file_extension: '.wav'
  clean_train_files_path: ./datasets/my_speech_dataset/clean_train
  noisy_train_files_path: ./datasets/my_speech_dataset/noisy_train
  clean_test_files_path: ./datasets/my_speech_dataset/clean_test
  noisy_test_files_path: ./datasets/my_speech_dataset/noisy_test

training:
  epochs: 50
  device: cuda:0
  optimizer: Adam

mlflow:
  uri: ./experiments_outputs/mlruns

hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

You can also find ready-to-use examples in the `config_file_examples/` folder.

## Run the script

Edit `user_config.yaml` then open a terminal in the Speech Enhancement folder and run:

```powershell
python stm32ai_main.py
```

Or use a specific config file:

```powershell
python stm32ai_main.py --config-path=path_to_the_folder_of_the_yaml --config-name=name_of_your_yaml_file
```

