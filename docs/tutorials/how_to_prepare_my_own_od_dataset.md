# How to prepare your own object detection dataset

To use your own dataset with ST Model Zoo object detection scripts, you need to have a dataset in one of the following formats: 
- **yolo_darknet**: Text files with normalized bounding box coordinates per image, paired with class IDs.
- **coco**: A single JSON file containing image info, object annotations with absolute bounding boxes, and category definitions.
- **voc**: One XML file per image describing objects with absolute bounding box coordinates and class names.

The dataloader API calls parse the annotations of the dataset once, keep them in memory and feed them to the data loaders. No conversion step and no intermediate file is needed before running the training through the training operation mode.

## Example:

### Set up the dataset

#### Case 1: COCO Format dataset
If you have a COCO format dataset, the dataset_name attribute should be set to coco and the format should also be set to coco. You must set:

train_images_path: directory containing your training images
train_annotations_path: COCO .json file containing the training annotations
data_dir: a temporary directory where the dataset is downloaded (only used if download_data is set to true)
Optionally, you can also provide the validation subset (val_images_path, val_annotations_path).

```` yaml
dataset:
  format: coco
  class_names: [person]
  dataset_name: coco
  exclude_unlabeled: true
  download_data: false
  max_gt: 20

  train_images_path: /local/data/OD_datasets/COCO/train2017
  train_annotations_path: /local/data/OD_datasets/COCO/annotations/person_keypoints_train2017.json

  val_images_path: /local/data/OD_datasets/COCO/val2017
  val_annotations_path: /local/data/OD_datasets/COCO/annotations/person_keypoints_val2017.json

````
#### Case 2: Pascal VOC Format dataset
If your dataset is in Pascal VOC format (one XML file per image), the dataset_name must be voc and the format must be voc. The dataloader will then parse your VOC annotations.

You must set:

* `train_images_path`: directory containing your training images
* `train_annotations_path`: directory containing the training XML annotation files
* `train_split`: directory containing the training XML annotation files

You can optionally also specify validation paths:

* ``val_images_path`: directory containing your validation images
* ``val_annotations_path`: directory containing the validation XML annotation files

Example:

```` yaml
dataset:
  format: voc
  class_names: [person, car, bicycle]
  dataset_name: voc
  exclude_unlabeled: true
  download_data: false
  max_gt: 50

  # Training subset
  train_images_path: /local/data/OD_datasets/VOC_custom/JPEGImages/train
  train_annotations_path: /local/data/OD_datasets/VOC_custom/Annotations/train
  train_split:  /local/data/OD_datasets/VOC_custom/ImageSets/Main/train.txt

  # Validation subset (optional)
  val_images_path: /local/data/OD_datasets/VOC_custom/JPEGImages/val
  val_annotations_path: /local/data/OD_datasets/VOC_custom/Annotations/val
  train_split:  /local/data/OD_datasets/VOC_custom/ImageSets/Main/val.txt
````
When you run the training (or evaluation/quantization) command with this configuration, the pipeline will:

1. Read images from train_images_path (and val_images_path if provided).
2. Read XML annotations from train_xml_dir (and val_xml_dir if provided).
3. Keep the parsed annotations in memory.
4. Use them for the actual training/evaluation/quantization.

#### Case 3: YOLO Darknet Format dataset
If your dataset is in YOLO Darknet format (one .txt annotation file per image with normalized bounding boxes), the dataset_name must be darknet_yolo and the format must also be darknet_yolo.

For this case, the loader expects a single root directory containing both images and their corresponding YOLO .txt files:

* `train_images_path`: directory containing the images and YOLO .txt annotation files
Within data_dir, a typical pattern is:
```
image_0001.jpg
image_0001.txt
image_0002.jpg
image_0002.txt
```
…
Example:

````yaml
dataset:
  format: darknet_yolo
  class_names: [person, car, bicycle]
  dataset_name: darknet_yolo
  exclude_unlabeled: true
  download_data: false
  max_gt: 50

  # Training subset
  train_images_path: /local/data/OD_datasets/YOLO_Darknet/train
  train_annotations_path: /local/data/OD_datasets/YOLO_Darknet/train

  # Validation subset (optional)
  val_images_path: /local/data/OD_datasets/YOLO_Darknet/val
  val_annotations_path: /local/data/OD_datasets/YOLO_Darknet/val
````

With this configuration, the dataloader will:

1. Parse all images and .txt annotation files found under train_images_path and train_annotations_path. They might point to the same path if the JPG/JPEG/PNG and TXT files are hosted in the same directory.
2. Convert YOLO bounding boxes and class IDs into the internal representation used by the data loaders.
3. Keep the parsed annotations in memory.
4. Use them for training/evaluation/quantization.

