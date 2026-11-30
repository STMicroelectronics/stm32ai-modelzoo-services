# Arc Fault Detection models

AFD uses TensorFlow/Keras classifiers. Choose a registered architecture and input shape for training, or load a compatible Keras model to continue training.

| `model_name` | Architecture | Intended input |
|:--|:--|:--|
| `st_conv_time` | ST convolutional classifier | Time-domain waveforms |
| `st_conv_freq` | ST convolutional classifier | Frequency-domain waveforms |
| `st_dense_time` | ST dense classifier | Time-domain waveforms |
| `st_dense_freq` | ST dense classifier | Frequency-domain waveforms |
| `custom_model` | Example custom classifier | Determined by your implementation |

For the supplied ST models, set `model.input_shape` to `(n_channels, seq_len, 1)` and use the matching `preprocessing.time_domain` setting. The number of output classes comes from `dataset.class_names`. See [AFD datasets](datasets.md) for how rows become model inputs.

Pretrained models are loaded by name from the [ST Edge AI Model Explorer](https://edgeai.st.com/model-explorer/models), and only for the combinations in the [checkpoint registry](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/tf/wrappers/models/models_urls.py). Select one with `model_name`, `pretrained_dataset_name`, `input_shape`, and `model_precision`; use `model_path` instead only for a local or custom model, since the two are mutually exclusive.

See the [training guide](training.md) for model selection and checkpoint initialization, and the [custom-model tutorial](../tutorials/how_to_define_and_train_my_own_model_afd.md) for defining and registering a new model. Verify quantizer and target compatibility for the chosen architecture before benchmarking it.
