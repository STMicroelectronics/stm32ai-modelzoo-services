# Semantic Segmentation datasets

This guide describes how to prepare the datasets used for training semantic segmentation models. The workflow is split into three sequential steps:

1. **Augment the Pascal VOC 2012 dataset** — add extra segmentation masks to increase the training set from ~1.5k to ~10.5k images.
2. **Build the COCO 2017 + Pascal VOC 2012 combined dataset** — merge both sources into a unified 21-class dataset.
3. **Create an n-class subset** — filter the combined dataset down to only the classes you care about.

## Dataset names in the service configuration

The dataset-preparation scripts use names such as `COCO2017_VOC2012` for output folders. In the TensorFlow service configuration, use `dataset_name` to select the dataset loader and `dataset_subsetname` to identify a prepared subset. For the person subset of the combined COCO 2017 and Pascal VOC 2012 dataset, configure:

```yaml
dataset:
    dataset_name: coco_voc
    dataset_subsetname: person
    class_names: ["background", "person"]
```

`dataset_name` selects the registered `coco_voc` loader. `dataset_subsetname` identifies the subset (and is used when matching pretrained weights); it does not create or filter the subset for you. The image and annotation paths in the same `dataset` section must point to the prepared subset, and `class_names` must match the class IDs in its masks. For a different subset, update its paths, subset name, and class list together. See the [training guide](training_tf.md) for the full configuration example.


## Step 1 — Augment Pascal VOC 2012

The Pascal VOC 2012 dataset ships with:
- **1 464 training images and masks**
- **1 449 validation images and masks**

Adding extra masks brings the training set to **10 583 images**.

### 1.1 Download the base dataset

Follow the instructions on the [Pascal VOC 2012 website](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) and place the dataset under `datasets/VOC2012_train_val/`.

### 1.2 Download the additional masks

Download the extra masks from the link below and place them under `datasets/VOC2012_train_val/SegmentationClassAug/`:

[Download Additional Masks](https://www.dropbox.com/scl/fi/xccys1fus0utdioi7nj4d/SegmentationClassAug.zip?rlkey=0wl8iz6sc40b3qf6nidun4rez&e=3&dl=0)

### 1.3 Generate `trainaug.txt`

Run the provided script to create `trainaug.txt`, which lists all augmented training image IDs (excluding those in `val.txt`).
The script and its config are available at:
- [`create_trainaug_txt.py`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/datasets/pascal_voc_2012/create_trainaug_txt.py)
- [`dataset_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/datasets/pascal_voc_2012/dataset_config.yaml)

```sh
python create_trainaug_txt.py --config-path dataset_config.yaml
```

### Expected folder structure

```
datasets/
└── VOC2012_train_val/
    ├── Annotations/
    ├── calibration_JPEGImages/
    ├── ImageSets/
    ├── JPEGImages/
    ├── SegmentationClass/
    ├── SegmentationClassAug/
    ├── SegmentationObject/
    └── devkit_doc.pdf
```

---

## Step 2 — Build the COCO 2017 + Pascal VOC 2012 combined dataset

This step merges COCO 2017 and the augmented Pascal VOC 2012 into a single 21-class dataset. **Step 1 must be completed first.**

### 2.1 Configuration

Edit [`dataset_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/datasets/coco_2017_pascal_voc_2012/dataset_config.yaml):

The combined-dataset script uses nested `coco`, `voc`, and `output` sections. The checked-in config is a starting point; update the paths to match where you downloaded the source datasets and where you want the combined output. Its required structure is:

```yaml
coco:
    annotations_path: ../COCO2017/annotations/instances_train2017.json
    images_path: ../COCO2017/train2017/
voc:
    images_path: ../VOC2012_train_val/JPEGImages/
    masks_path: ../VOC2012_train_val/SegmentationClassAug/
    txt_training_file: ../VOC2012_train_val/ImageSets/Segmentation/trainaug.txt
    txt_val_file: ../VOC2012_train_val/ImageSets/Segmentation/val.txt
output:
    final_images_path: ../COCO2017_VOC2012/JPEGImages
    final_masks_path: ../COCO2017_VOC2012/SegmentationClassAug
    final_txt_training_file: ../COCO2017_VOC2012/trainaug.txt
    final_txt_val_file: ../COCO2017_VOC2012/val.txt
smallest_annotation_area: 1000
voc_categories: [airplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow,
                                 dining table, dog, horse, motorcycle, person, potted plant, sheep,
                                 couch, train, tv]
```

The combined-dataset script is available at [`dataset_creation.py`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/datasets/coco_2017_pascal_voc_2012/dataset_creation.py). Use bare image IDs in the generated train and validation list files (without `.jpg` or `.png` extensions); the TensorFlow loader appends the corresponding extensions when reading images and masks.

### 2.2 Run the script

The script is available at [`dataset_creation.py`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/datasets/coco_2017_pascal_voc_2012/dataset_creation.py).

```bash
python dataset_creation.py --config-path ./dataset_config.yaml
```

### Expected folder structure

```
COCO2017_VOC2012/
├── JPEGImages/
├── SegmentationClassAug/
├── trainaug.txt
└── val.txt
```

---

## Step 3 — Create an n-class subset

Once the combined dataset is ready, use this step to filter it down to only the classes relevant to your application (e.g. indoor objects, persons only, etc.).

### 3.1 Configuration

Edit [`dataset_config.yaml`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/datasets/n_class_coco_2017_pascal_voc_2012/dataset_config.yaml) to specify your target classes and filtering threshold. The train and validation list files must contain bare image IDs, one per line; the script adds `.jpg` and `.png` when it opens the corresponding image and mask:

```yaml
image_dir: "../COCO2017_VOC2012/JPEGImages"
mask_dir: "../COCO2017_VOC2012/SegmentationClassAug"
train_ids_file: "../COCO2017_VOC2012/trainaug.txt"
val_ids_file: "../COCO2017_VOC2012/val.txt"
output_base_dir: "../"
dataset_name: "indoor_COCO2017_VOC2012"
interesting_classes: ["background", "bottle", "chair", "dining table", "person", "tv/monitor"]
pixel_threshold: 800
```

- `interesting_classes`: the classes to keep (always include `"background"`).
- `pixel_threshold`: an image is retained only if at least one selected non-background class covers more than this many pixels; images that do not meet that minimum are discarded.

> **Tip:** change `interesting_classes` to build any custom subset — persons only, outdoor scenes, etc.

### 3.2 Run the script

The script is available at [`dataset_creation.py`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/semantic_segmentation/datasets/n_class_coco_2017_pascal_voc_2012/dataset_creation.py).

```bash
python dataset_creation.py --config-path ./dataset_config.yaml
```

### Expected folder structure

```
indoor_COCO2017_VOC2012/
├── JPEGImages/
├── SegmentationClassAug/
├── train.txt
└── val.txt
```

### 3.3 Use the subset in a TensorFlow configuration

After creating the subset, point the TensorFlow `dataset` section to its images, masks, and ID lists. Set `class_names` in exactly the same order used for `interesting_classes` in the subset-generation config; the masks are remapped to these class IDs, starting at zero.

For example, if the generated folder is `datasets/indoor_COCO2017_VOC2012/` and the selected classes are background, bottle, chair, dining table, person, and tv/monitor:

```yaml
dataset:
    dataset_name: coco_voc
    dataset_subsetname: indoor
    class_names: ["background", "bottle", "chair", "dining table", "person", "tv/monitor"]

    train_images_path: ./datasets/indoor_COCO2017_VOC2012/JPEGImages
    train_annotations_path: ./datasets/indoor_COCO2017_VOC2012/SegmentationClassAug
    train_files_path: ./datasets/indoor_COCO2017_VOC2012/train.txt
    val_images_path: ./datasets/indoor_COCO2017_VOC2012/JPEGImages
    val_annotations_path: ./datasets/indoor_COCO2017_VOC2012/SegmentationClassAug
    val_files_path: ./datasets/indoor_COCO2017_VOC2012/val.txt
```

Here `dataset_name: coco_voc` selects the TensorFlow loader; `dataset_subsetname: indoor` labels this custom subset and should be changed to a descriptive name for your subset. These paths assume the service is launched from the `semantic_segmentation` directory. Keep the class list and order consistent with `interesting_classes` in the subset-creation config.
