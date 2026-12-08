# Neural style transfer STM32 model zoo

Neural Style Transfer blends the content of one image with the visual style of another (e.g. a painting), generating artistic images in real time on STM32 devices.

## Operation modes

The `operation_mode` attribute defines the service you want to run for this use case. Each mode targets a specific stage of the model development workflow, from prediction to benchmarking on an STM32 board.

| operation_mode attribute | Operations |
|:---------------------------|:-----------|
| `prediction`   | Predict and generate the image blended with the style pattern using a float or quantized model |
| `benchmarking` | Benchmark a float or quantized model on an STM32 board |

The `model_type` attributes currently supported for the neural style transfer are:
- `xinet_picasso_muse` : is a lightweight Neural Style Transfer approach based on [XiNets](https://openaccess.thecvf.com/content/ICCV2023/papers/Ancilotto_XiNet_Efficient_Neural_Networks_for_tinyML_ICCV_2023_paper.pdf), neural networks especially developed for microcontrollers and embedded applications. It has been trained using the painting *La Muse* of **Pablo Picasso**. This model achieves an extremely lightweight transfer style mechanism and high-quality stylized outputs, significantly reducing computational complexity.


## You don't know where to start? You feel lost?

Remember that minimalistic yaml files are available [here](./config_file_examples/) to get a hands-on experience with specific services, and that all pre-trained models in the [STM32 model zoo](https://github.com/STMicroelectronics/stm32ai-modelzoo/) are provided with their configuration .yaml file used to generate them. These are very good starting points to start getting familiar with the model zoo!

```{toctree}
:maxdepth: 1

Prediction <../docs/neural_style_transfer_docs/prediction>
Benchmarking <../docs/neural_style_transfer_docs/benchmarking>
Deployment <../docs/neural_style_transfer_docs/deployment>
Models <../docs/neural_style_transfer_docs/models>
```
