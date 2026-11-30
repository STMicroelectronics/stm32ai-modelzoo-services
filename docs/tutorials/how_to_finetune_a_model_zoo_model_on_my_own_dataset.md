# How to finetune a ST Model Zoo model on my own dataset

Finetuning allows you to take a pretrained model from the ST Model Zoo—already optimized for your use case with weights learned from large public datasets—and adapt it to your own data. This is typically faster and more efficient than training from scratch, especially when you have limited labeled data.

The workflow is consistent across all use cases: pick a pretrained model that matches your input requirements, configure your dataset paths and parameters in `user_config.yaml`, select an operation mode (training, or training + quantization + evaluation/benchmarking), and run the standard `stm32ai_main.py` script.

The dataset format, class definitions, and configuration details vary by use case, so refer to the section that matches your project below.


```{toctree}
:maxdepth: 1
:caption: Use-case specific pages

Audio Event Detection<how_to_finetune_a_model_zoo_model_on_my_own_dataset_aed>
Arc Fault Detection<how_to_finetune_a_model_zoo_model_on_my_own_dataset_afd>
Gaze Estimation<how_to_finetune_a_model_zoo_model_on_my_own_dataset_ge>
Human Activity Recognition<how_to_finetune_a_model_zoo_model_on_my_own_dataset_har>
Image Classification<how_to_finetune_a_model_zoo_model_on_my_own_dataset_ic>
Object Detection<how_to_finetune_a_model_zoo_model_on_my_own_dataset_od>
Pose Estimation<how_to_finetune_a_model_zoo_model_on_my_own_dataset_pe>
Re-Identification<how_to_finetune_a_model_zoo_model_on_my_own_dataset_reid>
Semantic Segmentation<how_to_finetune_a_model_zoo_model_on_my_own_dataset_semseg>
Time Series Regression<how_to_finetune_a_model_zoo_model_on_my_own_dataset_tsr>
```
