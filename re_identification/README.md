# Re-Identification (ReID) STM32 model zoo

Re-Identification matches individuals across different camera views or time frames by comparing feature embeddings, enabling applications such as person tracking and access monitoring on STM32 devices.

## Operation modes

The `operation_mode` attribute defines the service you want to run for this use case. Each mode targets a specific stage of the model development workflow, from training to deployment on an STM32 board. Chain modes combine multiple stages in a single run; in their names, `t` = training, `e` = evaluation, `q` = quantization, `b` = benchmark, `d` = deployment.

| operation_mode attribute | Operations |
|:-------------------------|:-----------|
| `training`               | Train a model from the variety of ReID models in the model zoo **(BYOD)** or your own model **(BYOM)** |
| `evaluation`             | Evaluate the Rank-N (1, 5, 10) accuracy, and mean Average Precision (mAP) of a float or quantized model on a test dataset (query + gallery) |
| `quantization`           | Quantize a float model |
| `prediction`             | Predict the identities of the individuals in the input images of a float or quantized ReID model |
| `benchmarking`           | Benchmark a float or quantized model on an STM32 board |
| `deployment`             | Deploy a model on an STM32 board |
| `chain_tqeb`             | Sequentially: training, quantization of trained model, evaluation of quantized model, benchmarking of quantized model |
| `chain_tqe`              | Sequentially: training, quantization of trained model, evaluation of quantized model |
| `chain_eqe`              | Sequentially: evaluation of a float model,  quantization, evaluation of the quantized model |
| `chain_qb`               | Sequentially: quantization of a float model, benchmarking of quantized model |
| `chain_eqeb`             | Sequentially: evaluation of a float model,  quantization, evaluation of quantized model, benchmarking of quantized model |
| `chain_qd`               | Sequentially: quantization of a float model, deployment of quantized model |

There is no model_type on the ReID use case, but [here](https://github.com/STMicroelectronics/stm32ai-modelzoo/blob/master/re-identification/README.md) can be found the list of the available models.

Remember that minimalistic yaml files are available [here](./config_file_examples/) to play with specific services, and that all pre-trained models in the [STM32 model zoo](https://github.com/STMicroelectronics/stm32ai-modelzoo/) are provided with their configuration .yaml file used to generate them. These are very good starting points to start playing with!

```{toctree}
:maxdepth: 1

Training <../docs/re_identification_docs/training>
Evaluation <../docs/re_identification_docs/evaluation>
Quantization <../docs/re_identification_docs/quantization>
Prediction <../docs/re_identification_docs/prediction>
Benchmarking <../docs/re_identification_docs/benchmarking>
Deployment <../docs/re_identification_docs/deployment>
Models <../docs/re_identification_docs/models>
Datasets <../docs/re_identification_docs/datasets>
```
