# Gaze Estimation model quantization

Gaze Estimation quantization supports Keras and ONNX models. The available quantizer is `Onnx_quantizer` for Keras and ONNX models.

For the shared quantization workflow follow the [STM32 model quantization guide](../common/quantization.md).

For advanced ONNX modes—including tensor inspection and Qmn/AdaQuant—see the [advanced ONNX quantization guide](../common/advanced_quantization.md).
As of now, mixed-precision quantization and calibration dataset search are not supported for Gaze Estimation models.

Gaze Estimation YAML examples are available in the public repository:

- **Standard quantization:** [PyTorch](../../gaze_estimation/config_file_examples_pt/quantization_config.yaml).
- **Chained services including quantization:** [chain_eqe](../../gaze_estimation/config_file_examples_pt/chain_eqe_config.yaml), [chain_eqeb](../../gaze_estimation/config_file_examples_pt/chain_eqeb_config.yaml), [chain_qb](../../gaze_estimation/config_file_examples_pt/chain_qb_config.yaml), [chain_qd](../../gaze_estimation/config_file_examples_pt/chain_qd_config.yaml), [chain_tqe](../../gaze_estimation/config_file_examples_pt/chain_tqe_config.yaml) and [chain_tqeb](../../gaze_estimation/config_file_examples_pt/chain_tqeb_config.yaml).
- **User configuration:** [PyTorch](../../gaze_estimation/user_config_pt.yaml).
