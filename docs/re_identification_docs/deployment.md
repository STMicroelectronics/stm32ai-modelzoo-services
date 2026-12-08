# Re-Identification deployment

Re-Identification deployment is supported on STM32N6570-DK and NUCLEO-N657X0-Q platforms. Hardware requirements, supported model formats, tools, and deployment steps vary by target. Follow the guide for your platform for the applicable setup instructions and configuration:

- [STM32N6 deployment guide](../common/deployment_N6.md)
 
Ready-to-use YAML examples are available in the Re-Identification configuration folder:

- **Deployment:** [STM32N6570-DK](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/re_identification/config_file_examples/deployment_config.yaml), [NUCLEO-N657X0-Q with SPI as an output](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/re_identification/config_file_examples/deployment_n6_nucleo_spi_config.yaml) and [NUCLEO-N657X0-Q with UVCL as an output](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/re_identification/config_file_examples/deployment_n6_nucleo_uvcl_config.yaml).
- **Quantization followed by deployment (`chain_qd`):** [STM32N6](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/re_identification/config_file_examples/chain_qd_config.yaml).