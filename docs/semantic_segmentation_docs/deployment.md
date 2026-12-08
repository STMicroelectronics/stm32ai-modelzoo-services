# Semantic Segmentation STM32 model deployment

Semantic segmentation deployment is supported on STM32N6 and STM32MPU platforms. Hardware requirements, supported model formats, tools, and deployment steps vary by target. Follow the guide for your platform for the applicable setup instructions and configuration:

- [STM32N6 deployment guide](../common/deployment_N6.md)
- [STM32MPU deployment guide](../common/deployment_mpu.md)
 
 
Ready-to-use YAML examples are available in the Semantic segmentation configuration folder:

- **Deployment:** [STM32N6](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples/deployment_n6_config.yaml) and [STM32MPU](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples/deployment_mpu_config.yaml).
- **Quantization followed by deployment (`chain_qd`):** [STM32N6](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples/chain_qd_config.yaml).
- **PyTorch STDC deployment:** [STM32N6](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/stdc/deployment_n6_config.yaml) and [STM32MPU](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/stdc/deployment_mpu_config.yaml).
- **PyTorch BiSeNetV2 deployment:** [STM32N6](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/bisenet/deployment_n6_config.yaml) and [STM32MPU](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/config_file_examples_pt/bisenet/deployment_mpu_config.yaml).