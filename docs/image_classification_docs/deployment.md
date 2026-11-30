# Image Classification deployment

Image Classification deployment is supported on STM32N6, STM32H7, and STM32MPU platforms. Hardware requirements, supported model formats, tools, and deployment steps vary by target. Follow the guide for your platform for the applicable setup instructions and configuration:

- [STM32N6 deployment guide](../common/deployment_N6.md)
- [STM32H7 deployment guide](../common/deployment_h7.md)
- [STM32MPU deployment guide](../common/deployment_mpu.md)
 
 
Ready-to-use YAML examples are available in the Image Classification configuration folder:

- **Deployment:** [STM32N6](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/deployment_n6_config.yaml), [STM32H7](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/deployment_h7_config.yaml), and [STM32MPU](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/deployment_mpu_config.yaml).
- **Quantization followed by deployment (`chain_qd`):** [STM32N6](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/chain_qd_n6_config.yaml) and [other targets](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/config_file_examples/chain_qd_config.yaml).