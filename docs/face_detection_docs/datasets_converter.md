# Dataset converter

`converter.py` converts annotations in COCO, Pascal VOC, or KITTI format to YOLO Darknet format, which is the input of the [dataset analysis](datasets_analysis.md) and [dataset create TFS](datasets_create_tfs.md) tools. It is located in [face_detection/datasets/dataset_converter](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/face_detection/datasets/dataset_converter).

## Configure the conversion

Edit [dataset_config.yaml](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/face_detection/datasets/dataset_converter/dataset_config.yaml). `dataset.format` selects the conversion, and the section of the same name sets its paths. For a COCO dataset:

```yaml
dataset:
  format: coco_format
  class_names: [face]

coco_format:
  images_path: <images-directory>
  json_annotations_file_path: <coco-annotations.json>
  export_dir: <output-directory>
```

For a Pascal VOC dataset:

```yaml
dataset:
  format: voc_format
  class_names: [face]

voc_format:
  images_path: <JPEGImages-directory>
  xml_files_path: <Annotations-directory>
  export_dir: <output-directory>
```

For a KITTI dataset, set `format: kitti_format` and the `kitti_format` section with `annotations_dir`, `images_path`, and `export_dir`.

- `class_names` lists the classes to keep. A class that is not found in the annotations stops the conversion.
- For Pascal VOC and KITTI, the image that belongs to an annotation file `<name>.xml` or `<name>.txt` must be `<name>.jpg`.

## Run the conversion

Run the script from its folder:

```bash
python converter.py
```

To use a configuration file located elsewhere, for example from `face_detection/datasets`:

```bash
python dataset_converter/converter.py --config-path ./dataset_converter/ --config-name dataset_config.yaml
```

The images that contain at least one object of `class_names` are copied to `export_dir`, each with a `.txt` file in YOLO Darknet format: one `class_id x_center y_center width height` line per object, normalized to [0, 1]. `class_id` is the index of the class in `class_names`. Images without objects of these classes are not exported.
