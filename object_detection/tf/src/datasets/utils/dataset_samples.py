# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
import glob
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple
import numpy as np
from tqdm import tqdm
from PIL import Image
from .dataset_analyzers import parse_label_file
from .dataset_converters import classes_inspector

# Annotation and image header reads are I/O bound, more threads than cores help
_NUM_IO_THREADS = min(32, (os.cpu_count() or 1) * 4)


class DatasetSamples(NamedTuple):
    """
    Image paths and ground-truth labels of a dataset split, held in memory.

    Attributes:
        image_paths: array of N image file paths
        labels: float32 array of shape [N, max_gt, 8]. Each row is
                [image_id, image_width, image_height, class_id, x_center, y_center, width, height],
                the box being normalized. Unused rows are padded with zeros after the first three columns.
    """
    image_paths: np.ndarray
    labels: np.ndarray


def _build_samples(samples,
                   images_path: str,
                   class_names: list,
                   num_samples: int = None,
                   exclude_unlabeled_images: bool = False,
                   padded_labels_size: int = 20) -> DatasetSamples:
    """
    Turn a stream of annotated samples into padded in-memory arrays.

    Args:
        samples: iterable of (image_file_name, image_width, image_height, labels) tuples,
                 labels being a list of [class_id, x_center_norm, y_center_norm, w_norm, h_norm].
                 Dimensions may be None, in which case they are read from the image file.
        images_path: directory containing the images (.jpg)
        class_names: list of class names, indexed by class_id
        num_samples: total number of samples, used for the progress bar only
        exclude_unlabeled_images: skip images without ground truth
        padded_labels_size: maximum number of detections per image

    Returns:
        DatasetSamples
    """
    if not class_names:
        raise ValueError("class_names must be a non-empty list")

    if padded_labels_size is None:
        padded_labels_size = 20
    if padded_labels_size <= 0:
        raise ValueError("Error getting maximum number of detections")

    truncated = 0
    background = 0
    missing_images = 0
    num_images = 0

    image_paths = []
    all_labels = []

    for file_name, img_width, img_height, labels in tqdm(samples, total=num_samples):
        num_images += 1
        file_name = os.path.basename(file_name)
        jpg_path = os.path.join(images_path, file_name)
        if not os.path.isfile(jpg_path):
            missing_images += 1
            continue

        if img_width is None or img_height is None:
            with Image.open(jpg_path) as pil_img:
                img_width, img_height = pil_img.size

        is_background = not labels
        if is_background:
            background += 1
            if exclude_unlabeled_images:
                continue
            labels = [[0., 0., 0., 0., 0.]]

        if len(labels) > padded_labels_size:
            truncated += 1
            labels = labels[:padded_labels_size]

        # avoid id = 0
        img_id = len(image_paths) + 1

        padded_labels = np.zeros((padded_labels_size, 8), dtype=np.float32)
        padded_labels[:, 0] = img_id
        padded_labels[:, 1] = img_width
        padded_labels[:, 2] = img_height
        padded_labels[:len(labels), 3:] = labels

        image_paths.append(jpg_path)
        all_labels.append(padded_labels)

    print("Number of annotated entries:", num_images)
    if missing_images:
        print("Missing image files (skipped): {}".format(missing_images))
    print("Truncated examples due to number of labels greater than padding size: {}  ({:.1f}%)".format(
        truncated, 100 * truncated / num_images if num_images else 0.0
    ))
    print("Remaining examples: {}   ({:.1f}%)".format(
        len(image_paths), 100 * len(image_paths) / num_images if num_images else 0.0
    ))
    print("Background images: {}   ({:.1f}%)".format(
        background, 100 * background / num_images if num_images else 0.0
    ))
    if exclude_unlabeled_images and background:
        print("exclude_unlabeled is enabled: these background images were excluded.")

    if not image_paths:
        raise ValueError(f"Could not find any annotated image in {images_path}")

    return DatasetSamples(image_paths=np.array(image_paths), labels=np.stack(all_labels))


def coco_ground_truth(samples: DatasetSamples, class_names: list) -> dict:
    """
    Build the COCO-format ground truth (boxes in original image coordinates) of a set of samples.

    COCO bbox format:  [x_min_abs, y_min_abs, w_abs, h_abs]
    COCO category_id starts at 1, whereas class_id starts at 0.

    Args:
        samples: the samples to build the ground truth of
        class_names: list of class names, indexed by class_id

    Returns:
        dict with the "images", "annotations" and "categories" COCO keys
    """
    coco_images = []
    coco_annotations = []
    ann_id = 1

    for image_path, labels in zip(samples.image_paths, samples.labels):
        img_id = int(labels[0, 0])
        img_width = int(labels[0, 1])
        img_height = int(labels[0, 2])
        coco_images.append({
            "id": img_id,
            "file_name": os.path.basename(image_path),
            "width": img_width,
            "height": img_height,
        })

        # Background placeholders and padding rows have an all-zero box and class
        for class_id, x_c_norm, y_c_norm, w_norm, h_norm in labels[np.any(labels[:, 3:] != 0, axis=1), 3:]:
            x_min = (x_c_norm - w_norm / 2) * img_width
            y_min = (y_c_norm - h_norm / 2) * img_height
            w_abs = w_norm * img_width
            h_abs = h_norm * img_height
            coco_annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": int(class_id) + 1,
                "bbox": [round(float(x_min), 2), round(float(y_min), 2), round(float(w_abs), 2), round(float(h_abs), 2)],
                "area": round(float(w_abs * h_abs), 2),
                "iscrowd": 0,
            })
            ann_id += 1

    category_ids = sorted({ann["category_id"] for ann in coco_annotations})
    return {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [{"id": cat_id, "name": class_names[cat_id - 1]} for cat_id in category_ids],
    }


def _log_header(source_format: str, images_path: str, annotations_path: str,
                padded_labels_size: int) -> None:
    print("\nLoading dataset annotations:")
    print("---------------------------")
    print("Source format:", source_format)
    print("Images root:", images_path)
    print("Annotations root:", annotations_path)
    print("Padded labels size:", padded_labels_size)


def _read_coco_samples(annotations_file: str, class_names: list):
    """
    Return the number of images and a generator of (file_name, width, height, yolo_labels) tuples
    from a COCO JSON annotations file.
    """
    with open(annotations_file, "r") as f:
        coco_data = json.load(f)

    id_to_name = {cat["id"]: cat["name"] for cat in coco_data["categories"]}
    used_category_ids = {ann["category_id"] for ann in coco_data["annotations"]}
    available_classes = sorted({id_to_name[i] for i in used_category_ids if i in id_to_name})
    classes_inspector([c for c in class_names if c not in available_classes], available_classes)

    class_index = {name: idx for idx, name in enumerate(class_names)}
    category_to_class = {cat_id: class_index[name]
                         for cat_id, name in id_to_name.items() if name in class_index}

    annotations_by_image = defaultdict(list)
    for ann in coco_data["annotations"]:
        class_id = category_to_class.get(ann["category_id"])
        if class_id is not None:
            annotations_by_image[ann["image_id"]].append((class_id, ann["bbox"]))

    def samples():
        for image_info in coco_data["images"]:
            width = image_info["width"]
            height = image_info["height"]
            labels = [[float(class_id), (x + w / 2) / width, (y + h / 2) / height, w / width, h / height]
                      for class_id, (x, y, w, h) in annotations_by_image.get(image_info["id"], [])]
            yield image_info["file_name"], width, height, labels

    return len(coco_data["images"]), samples()


def _read_voc_sample(img_id: str, annotations_path: str, class_index: dict):
    """
    Return (file_name, width, height, yolo_labels, seen_classes) from the Pascal VOC XML
    annotations of an image, or None if they are missing or incomplete.
    """
    xml_path = os.path.join(annotations_path, f"{img_id}.xml")
    if not os.path.isfile(xml_path):
        return None

    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        return None
    width_node = size.find("width")
    height_node = size.find("height")
    if width_node is None or height_node is None:
        return None
    width = int(width_node.text)
    height = int(height_node.text)

    labels = []
    seen_classes = set()
    for obj in root.findall("object"):
        name_node = obj.find("name")
        bbox = obj.find("bndbox")
        if name_node is None or bbox is None:
            continue
        seen_classes.add(name_node.text)
        class_id = class_index.get(name_node.text)
        if class_id is None:
            continue
        corners = [bbox.find(tag) for tag in ("xmin", "ymin", "xmax", "ymax")]
        if any(node is None for node in corners):
            continue
        xmin, ymin, xmax, ymax = (float(node.text) for node in corners)
        labels.append([float(class_id),
                       (xmin + xmax) / (2 * width),
                       (ymin + ymax) / (2 * height),
                       (xmax - xmin) / width,
                       (ymax - ymin) / height])

    return f"{img_id}.jpg", width, height, labels, seen_classes


def _read_voc_samples(annotations_path: str, split_file: str, class_names: list):
    """
    Yield (file_name, width, height, yolo_labels) tuples from the Pascal VOC XML
    annotations of the images listed in a split file.
    The annotation files are read in parallel as this is bound by file accesses.
    """
    with open(split_file, "r") as f:
        image_ids = [line.strip().split()[0] for line in f if line.strip()]

    class_index = {name: idx for idx, name in enumerate(class_names)}
    seen_classes = set()

    with ThreadPoolExecutor(max_workers=_NUM_IO_THREADS) as executor:
        for sample in executor.map(lambda img_id: _read_voc_sample(img_id, annotations_path, class_index),
                                   image_ids):
            if sample is None:
                continue
            file_name, width, height, labels, sample_classes = sample
            seen_classes.update(sample_classes)
            yield file_name, width, height, labels

    missing_classes = [c for c in class_names if c not in seen_classes]
    if missing_classes:
        print("Warning: the following classes were not found in the dataset: {}".format(missing_classes))


def _read_darknet_sample(jpg_path: str, annotations_path: str):
    """
    Return (file_name, width, height, yolo_labels) of an image of a Darknet YOLO dataset.
    """
    labels = parse_label_file(os.path.join(annotations_path, Path(jpg_path).stem + ".txt"))
    with Image.open(jpg_path) as pil_img:
        width, height = pil_img.size
    return os.path.basename(jpg_path), width, height, labels


def _read_darknet_samples(images_path: str, annotations_path: str):
    """
    Yield (file_name, width, height, yolo_labels) tuples from a Darknet YOLO dataset.
    The files are read in parallel as this is bound by file accesses.
    """
    jpg_paths = glob.glob(os.path.join(images_path, "*.jpg"))
    with ThreadPoolExecutor(max_workers=_NUM_IO_THREADS) as executor:
        yield from executor.map(lambda jpg_path: _read_darknet_sample(jpg_path, annotations_path), jpg_paths)


def load_coco_samples(images_path: str,
                      annotations_file: str,
                      class_names: list,
                      exclude_unlabeled_images: bool = False,
                      padded_labels_size: int = 20) -> DatasetSamples:
    """
    Load the samples of a COCO dataset from its JSON annotations file.
    """
    if not os.path.isdir(images_path):
        raise ValueError(f"images_path '{images_path}' does not exist or is not a directory")
    if not os.path.isfile(annotations_file):
        raise ValueError(f"annotations_file '{annotations_file}' does not exist or is not a file")

    _log_header("coco", images_path, annotations_file, padded_labels_size)

    num_samples, samples = _read_coco_samples(annotations_file, class_names)
    return _build_samples(samples,
                          images_path=images_path,
                          class_names=class_names,
                          num_samples=num_samples,
                          exclude_unlabeled_images=exclude_unlabeled_images,
                          padded_labels_size=padded_labels_size)


def load_voc_samples(images_path: str,
                     annotations_path: str,
                     split_file: str,
                     class_names: list,
                     exclude_unlabeled_images: bool = False,
                     padded_labels_size: int = 20) -> DatasetSamples:
    """
    Load the samples of a Pascal VOC dataset from its XML annotations and split file.
    """
    if not os.path.isdir(images_path):
        raise ValueError(f"images_path '{images_path}' does not exist or is not a directory")
    if not os.path.isdir(annotations_path):
        raise ValueError(f"annotations_path '{annotations_path}' does not exist or is not a directory")
    if not os.path.isfile(split_file):
        raise ValueError(f"split_file '{split_file}' does not exist or is not a file")

    _log_header("voc", images_path, annotations_path, padded_labels_size)

    with open(split_file, "r") as f:
        num_samples = sum(1 for line in f if line.strip())

    return _build_samples(_read_voc_samples(annotations_path, split_file, class_names),
                          images_path=images_path,
                          class_names=class_names,
                          num_samples=num_samples,
                          exclude_unlabeled_images=exclude_unlabeled_images,
                          padded_labels_size=padded_labels_size)


def load_darknet_samples(dataset_path: str,
                         annotations_path: str,
                         class_names: list,
                         exclude_unlabeled_images: bool = False,
                         padded_labels_size: int = 20) -> DatasetSamples:
    """
    Load the samples of a Darknet YOLO dataset from its images and native txt labels.

    YOLO label format: [class_id, x_center_norm, y_center_norm, w_norm, h_norm]

    Args:
        dataset_path: directory containing images (.jpg)
        annotations_path: directory containing the YOLO .txt labels
        class_names: list of class names, indexed by class_id
        exclude_unlabeled_images: skip images with empty labels
        padded_labels_size: maximum number of detections per image
    """
    if not os.path.isdir(dataset_path):
        raise ValueError(f"dataset_path '{dataset_path}' does not exist or is not a directory")
    if not os.path.isdir(annotations_path):
        raise ValueError(f"annotations_path '{annotations_path}' does not exist or is not a directory")

    _log_header("darknet_yolo", dataset_path, annotations_path, padded_labels_size)

    num_samples = len(glob.glob(os.path.join(dataset_path, "*.jpg")))
    if num_samples == 0:
        raise ValueError(f"Could not find any .jpg file in dataset root directory {dataset_path}")

    return _build_samples(_read_darknet_samples(dataset_path, annotations_path),
                          images_path=dataset_path,
                          class_names=class_names,
                          num_samples=num_samples,
                          exclude_unlabeled_images=exclude_unlabeled_images,
                          padded_labels_size=padded_labels_size)
