# Depth Estimation Benchmarking

Depth-estimation models can be benchmarked with the shared Model Benchmarking service. The checked-in configurations provide FastDepth examples using a 320 × 320 model pretrained on NYU Depth V2; configure a compatible model of your choice for your benchmark.

The common guide explains model selection, tool configuration, running a benchmark, and viewing results: [STM32 model benchmarking](../common/benchmarking.md).

Use the ready-to-edit configuration examples:

- [MCU benchmarking configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/depth_estimation/config_file_examples/benchmarking_config.yaml) targets the STM32N6570-DK by default. Change `benchmarking.board` to another supported MCU board as needed.
- [MPU benchmarking configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/depth_estimation/config_file_examples/benchmarking_mpu_config.yaml) targets the STM32MP257F-EV1.



