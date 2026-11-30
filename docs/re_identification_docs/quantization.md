# Re-identification model quantization

Re-identification quantization supports Keras and ONNX models. The available quantizers are `TFlite_converter` for Keras models and `Onnx_quantizer` for Keras and ONNX models.

For the shared quantization workflow follow the [STM32 model quantization guide](../common/quantization.md).

Re-identification YAML examples are available in the public repository:
- **Standard quantization:** [quantization_config.yaml](../../re_identification/config_file_examples/quantization_config.yaml).
- **Chained services including quantization:** [chain_eqe](../../re_identification/config_file_examples/chain_eqe_config.yaml), [chain_eqeb](../../re_identification/config_file_examples/chain_eqeb_config.yaml), [chain_qb](../../re_identification/config_file_examples/chain_qb_config.yaml), [chain_qd](../../re_identification/config_file_examples/chain_qd_config.yaml), [chain_tqe](../../re_identification/config_file_examples/chain_tqe_config.yaml) and [chain_tqeb](../../re_identification/config_file_examples/chain_tqeb_config.yaml).
- **User configuration:** [user_config.yaml](../../re_identification/user_config.yaml).
