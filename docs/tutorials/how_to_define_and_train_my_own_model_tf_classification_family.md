# How to define and train my own model for Human Activity Recognition, Hand Posture, Image Classification, and Re-Identification

Supported use cases:
- Human Activity Recognition
- Hand Posture
- Image Classification
- Re-Identification

These use cases share the same TensorFlow/Keras custom-model entry pattern.

## Define your custom model

Create or edit:

- `<use_case>/tf/src/models/custom_model.py`

Implement a `get_custom_model(...)` function and set:

```yaml
model:
  model_name: custom
```

## Define my model 

```python
from typing import Optional, Tuple
import tensorflow as tf
from tensorflow.keras import layers


def get_custom_model(
  num_classes: int,
  input_shape: Tuple[int, int, int],
  dropout: Optional[float] = None,
  **kwargs,
) -> tf.keras.Model:
  inputs = tf.keras.Input(shape=input_shape)
  x = layers.Conv2D(16, 3, padding="same", use_bias=False)(inputs)
  x = layers.BatchNormalization()(x)
  x = layers.ReLU()(x)
  x = layers.MaxPooling2D()(x)
  x = layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
  x = layers.BatchNormalization()(x)
  x = layers.ReLU()(x)
  x = layers.GlobalAveragePooling2D()(x)
  if dropout:
    x = layers.Dropout(dropout)(x)
  outputs = layers.Dense(num_classes, activation="softmax")(x)
  return tf.keras.Model(inputs=inputs, outputs=outputs, name="custom_model")
```

or for Binary classification:

```python
def get_custom_model(
  input_shape: Tuple[int, int, int],
  dropout: Optional[float] = None,
  **kwargs,
) -> tf.keras.Model:
  inputs = tf.keras.Input(shape=input_shape)
  x = layers.Conv2D(16, 3, padding="same", use_bias=False)(inputs)
  x = layers.BatchNormalization()(x)
  x = layers.ReLU()(x)
  x = layers.MaxPooling2D()(x)
  x = layers.GlobalAveragePooling2D()(x)
  if dropout:
    x = layers.Dropout(dropout)(x)
  outputs = layers.Dense(1, activation="sigmoid")(x)
  return tf.keras.Model(inputs=inputs, outputs=outputs, name="custom_model")
```

## YAML Configuration example:

```yaml
operation_mode: training

model:
  model_name: custom
  input_shape: [height, width, channels]

dataset:
  class_names: [<class-1>, <class-2>]
  training_path: <path-to-training-data>
  validation_path: <path-to-validation-data>
  validation_split: 0.2

training:
  batch_size: 32
  epochs: 50
```

Use-case dataset examples:

```yaml
# Image Classification
dataset:
  dataset_name: food101
  class_names: [class_a, class_b]
  training_path: ./datasets/food101/train
  validation_path: ./datasets/food101/val
```

```yaml
# Re-Identification
dataset:
  dataset_name: deepsportradar
  class_names: [person]
  training_path: ./datasets/reid/train
  validation_path: ./datasets/reid/val
  test_query_path: ./datasets/reid/test/query
  test_gallery_path: ./datasets/reid/test/gallery
```

## Run

```bash
python stm32ai_main.py
```

Or:

```bash
python stm32ai_main.py --config-path=<path_to_yaml_folder> --config-name=<yaml_filename>
```