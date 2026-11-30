# How to fine-tune an ST semantic segmentation model on your dataset

With ST Model Zoo, you can easily pick an already pretrained model and finetune it on your own dataset for Semantic Segmentation.

## Pick a pretrained model

Find the model you would like to based on it's input size and performance on various benchmarks.

## Operation modes:

Depending on what you want to do, you can use the operation modes below:
- Training:
    - To simply train the model on my data and get as output the trained tensorflow model (.keras).
- Chain_tqe:
    - To train, quantize and evaluate the model in one go. You get as ouput both the train and quantized trained models (.keras and .tflite)
- Chain_tqeb:
    - To train, quantize, evaluate and benchmark the quantized model in one go.


The most important parts here are to define:
- The operation mode to training
- The data paths
- Define which and how many classes you want to detect
- Choose a model, its pretrained weights and input size
- The other training parameters

```yaml
# user_config.yaml

general:
  project_name: segmentation
  saved_models_dir: saved_models
  gpu_memory_limit: 12
  global_seed: 127
  display_figures: False

operation_mode: training

model:
  model_type: deeplab
  model_name: st_deeplabv3_mnv2_a050_s16_asppv2
  input_shape: (416, 416, 3)
  pretrained : True 
  pretrained_dataset_name: coco_2017_pascal_voc_2012

dataset:
  dataset_name: person_coco_2017_pascal_voc_2012
  class_names: ["background", "person"]
  # path for data to be use for the training of the model
  train_images_path: ./datasets/person_coco_2017_pascal_voc_2012/JPEGImages
  train_annotations_path: ./datasets/person_coco_2017_pascal_voc_2012/SegmentationClassAug
  train_files_path: ./datasets/person_coco_2017_pascal_voc_2012/ImageSets/Segmentation/trainaug.txt
  # path for data to be use for the validation of the model
  val_images_path: ./datasets/person_coco_2017_pascal_voc_2012/JPEGImages
  val_annotations_path: ./datasets/person_coco_2017_pascal_voc_2012/SegmentationClassAug
  val_files_path: ./datasets/person_coco_2017_pascal_voc_2012/ImageSets/Segmentation/val.txt
  validation_split: 
  
# preprocessing to rescale and resize the data to the model input size define below
preprocessing:
  rescaling: {scale: 1/127.5, offset: -1}
  resizing:
    aspect_ratio: fit
    interpolation: bilinear 
  color_mode: rgb

# Optional
data_augmentation:   
  random_contrast:
    factor: 0.4
    change_rate: 1.0
  random_posterize:
    bits: (4, 8)
    change_rate: 0.025
  random_brightness:
    factor: 0.05
    change_rate: 1.0

training:
  dropout: 0.6
  batch_size: 16
  epochs: 300
  optimizer:
    Adam:
      learning_rate: 0.005
  callbacks:          
    ReduceLROnPlateau:
      monitor: val_accuracy
      mode: max
      factor: 0.5
      patience: 40
      min_lr: 1.0e-05
    EarlyStopping:
      monitor: val_accuracy
      mode: max
      restore_best_weights: true
      patience: 60

mlflow:
  uri: ./experiments_outputs/mlruns

hydra:
  run:
    dir: ./experiments_outputs/${now:%Y_%m_%d_%H_%M_%S}
```

For the Chain_tqe and Chain_tqeb operation modes, you need to edit the config file to add parts related to the quantization and benchmark.
Look at the documentation linked above for more details.

You can also find examples of user_config.yaml for any operation mode [here](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/semantic_segmentation/config_file_examples)

## Run the script:

Edit the user_config.yaml then open a terminal (make sure to be in the UC folder). Finally, run the command:

```powershell
python stm32ai_main.py
```
You can also use any .yaml file using command below:
```powershell
python stm32ai_main.py --config-path=path_to_the_folder_of_the_yaml --config-name=name_of_your_yaml_file
```