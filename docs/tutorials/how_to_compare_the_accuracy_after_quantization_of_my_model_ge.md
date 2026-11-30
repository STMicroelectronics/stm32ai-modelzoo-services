# How to compare pose estimation model accuracy after quantization

The quantization process optimizes the model for efficient deployment on embedded devices by reducing its memory usage (Flash/RAM) and accelerating its inference time, with minimal degradation in model accuracy. With ST Model Zoo, you can easily check the accuracy of your model, quantize your model and compare this accuracy after quantization. You can also simply do one of these actions alone.

## Operation modes:

Depending on what you want to do, you can use the operation modes below:
- Evaluate:
    - To evaluate a model, quantized or not (.keras, .tflite or QDQ onnx)
- Chain_eqe:
    - To evaluate a model, quantize it and evaluate it again after quantization for comparison.
- Chain_eqeb:
    - To also add a benchmark of the quantized model.

For details about configuration parameters, see the pose estimation use case documentation.


## User_config.yaml:

The way ST Model Zoo works is that you edit the user_config.yaml available for each use case and run the stm32ai_main.py python script. 

Here is an example where we evaluate a .keras model before quantizing it and evaluate it again for comparison:

The most important parts to define are:
- The model path
- The operation mode
- The dataset for quantization and test
- The preprocessing (usually the same used in training)

```yaml
# user_config.yaml


model:
    framework: "torch"
    model_name: "st_resnetmicro_actrelu_pt"
    input_shape: [3, 224, 224]
    model_precision: w8a8_ptq
    pretrained_dataset_name: ethxgaze


operation_mode: chain_eqe

dataset:
    dataset_name: ethxgaze
    data_dir: /local/data/mz_datasets/gaze_estimation/xgaze_224
    test_split: test
    reference_path: /local/data/mz_datasets/gaze_estimation/xgaze_224/ETH-XGaze # Set the official ETH-XGaze repo root for test/test_person_specific TXT labels.
    quantization_path: /local/data/mz_datasets/gaze_estimation/xgaze_224
    train_split: train
    quantization_split: 0.001
    quantization_max_samples: 256
    seed: 42
    workers: 4
    pin_mem: false

preprocessing:
    rescaling: {scale: 1/255, offset: 0}
    resizing: {interpolation: bilinear, aspect_ratio: fit}
    color_mode: rgb
    normalization:
      mean: [0.485, 0.456, 0.406]
      std: [0.229, 0.224, 0.225]

quantization:
    quantizer: onnx_quantizer
    quantization_type: PTQ
    operating_mode: default
    target_opset: 21
    granularity: per_channel
    export_dir: quantized_models
    onnx_quant_parameters:
      weightType: Int8
      activType: Int8
      calibrate_method: MinMax
    onnx_extra_options:
      WeightSymmetric: true
      ActivationSymmetric: false
      QuantizeBias: true

mlflow:
   uri: ./experiments_outputs/mlruns

hydra:
   run:
      dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```
When evaluating the model, it is highly recommended to use real data for the final quantization.

You can also find examples of user_config.yaml for any operation mode [here](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/gaze_estimation/config_file_examples_pt)


## Run the script:

Edit the user_config.yaml then open a terminal (make sure to be in the UC folder). Finally, run the command:

```powershell
python stm32ai_main.py
```
You can also use any .yaml file using command below:
```powershell
python stm32ai_main.py --config-path=path_to_the_folder_of_the_yaml --config-name=name_of_your_yaml_file
```
