# Pose Estimation datasets converter

The dataset converter `converter.py` converts the COCO person keypoints annotations to the YOLO Darknet pose format read by the Pose Estimation services, described in the [Datasets guide](datasets.md). COCO is the only supported input format.

## 1. Prepare the COCO dataset

Download the [COCO 2017](https://cocodataset.org/#download) images (`train2017` and `val2017`) and the annotations, and unzip them in the same folder. The converter needs this layout, where `PATH_TO_COCO` is the root folder:

```text
PATH_TO_COCO/
   train2017/
   val2017/
   annotations/
      person_keypoints_train2017.json
      person_keypoints_val2017.json
```

The converter needs the `faster-coco-eval` package, which is installed with the [requirements](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/requirements.txt) of the model zoo.

## 2. Run the converter

Run the script from the [`dataset_converter`](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/tree/main/pose_estimation/datasets/dataset_converter) folder with these arguments:

| Argument | Description |
|---|---|
| `--path` | Root folder of the COCO dataset. |
| `--pose` | `single` keeps the images with exactly one annotated person. `multi` keeps the images with at least one. Default: `single`. |
| `--keypoints` | `17` for the COCO keypoints, or `13` for the COCO keypoints with the 5 head keypoints merged into one. Default: `17`. |
| `--outputdir` | Output folder. Default: `./output`. |

For single pose estimation with 13 keypoints:

```bash
python converter.py --path PATH_TO_COCO --pose single --keypoints 13 --outputdir ./converted_coco
```

For multiple pose estimation with 17 keypoints:

```bash
python converter.py --path PATH_TO_COCO --pose multi --keypoints 17 --outputdir ./converted_coco
```

## 3. Use the converted dataset

The converted datasets are saved in `<outputdir>/single/13kpts/train|val` and `<outputdir>/multi/17kpts/train|val`, each containing the images and their `.txt` label files. A set is not converted again if its folder already exists.

The converter does not create a test set. Use the `val` folder as `test_path`, or split your own. Then set the paths and the number of keypoints in your configuration file:

```yaml
dataset:
  dataset_name: custom_coco
  keypoints: 13
  training_path: <outputdir>/single/13kpts/train
  test_path: <outputdir>/single/13kpts/val
```

The converter ignores the crowd annotations and the boxes of size 0, and drops the images in which no keypoint is labeled. See also [How to prepare my own pose estimation dataset](../tutorials/how_to_prepare_my_own_pe_dataset.md).
