# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
import os.path as osp

import cv2
import numpy as np
from torch.utils.data import Dataset

import semantic_segmentation.pt.src.transforms.transform_cv2 as T


# Person-mode constants (dataset_name == "cocostuff_person").
# 'person' is raw label id 0 in the COCO-Stuff seg_ann PNGs (0-indexed labelId).
_PERSON_RAW_ID = 0
_DEFAULT_PERSON_LISTS_DIR = osp.join(osp.dirname(osp.abspath(__file__)), "person_lists")


def _annotation_has_person(label_path):
    """True if the annotation PNG contains at least one person pixel."""
    if label_path is None:
        return False
    lab = cv2.imread(label_path, 0)
    return lab is not None and bool((lab == _PERSON_RAW_ID).any())

class CocoStuffDataset(Dataset):

    def __init__(self, cfg, mode="train"):
        super().__init__()

        assert mode in [
            "train",
            "valid",
            "val",
            "test",
            "quantization",
            "predict",
        ]

        self.cfg = cfg
        self.mode = mode

        self.n_cats = cfg.dataset.num_classes
        self.lb_ignore = 255

        # =========================================================
        # LABEL MAP
        # =========================================================
        self.lb_map = None
        dataset_name = cfg.dataset.dataset_name.lower()
        if dataset_name == "cocostuff":
            missing = [11, 25, 28, 29, 44, 65, 67, 68, 70, 82, 90]
            valid_classes = [
                i for i in range(182)
                if i not in missing
            ]

            self.lb_map = {
                raw_id: train_id
                for train_id, raw_id in enumerate(valid_classes)
            }

            self.lb_map[255] = 255

        elif dataset_name == "cocostuff_person":
            missing = [11, 25, 28, 29, 44, 65, 67, 68, 70, 82, 90]
            valid_classes = [
                i for i in range(182)
                if i not in missing
            ]

            # Binary person vs background: person (raw id 0) -> 1, every other
            # valid class -> 0, missing/void -> 255 (ignore, via convert_labels).
            self.lb_map = {raw_id: 0 for raw_id in valid_classes}
            self.lb_map[_PERSON_RAW_ID] = 1
            self.lb_map[255] = 255
        elif dataset_name == "custom":
            self.lb_map = None

        # =========================================================
        # PATHS
        # =========================================================
        if mode == "train":
            images_dir = cfg.dataset.train_images_path
            labels_dir = cfg.dataset.train_annotations_path


        elif mode == "quantization":
            images_dir = getattr(
                cfg.dataset,
                "quantization_path",
                None
            )

            # fallback to train images if quantization path not provided
            quantization_uses_train = images_dir is None or images_dir == ""
            if quantization_uses_train:
                images_dir = cfg.dataset.train_images_path
                print("Quantization uses train images.")

            labels_dir = None

        elif mode in ["valid", "val"]:
            images_dir = cfg.dataset.val_images_path
            labels_dir = cfg.dataset.val_annotations_path


        elif mode == "test":
            images_dir = cfg.dataset.test_images_path
            labels_dir = cfg.dataset.test_annotations_path


        elif mode == "predict":
            images_dir = cfg.dataset.prediction_path
            labels_dir = None


        else:
            raise ValueError(f"Unsupported mode: {mode}")

        self.images_dir = images_dir
        self.labels_dir = labels_dir

        # =========================================================
        # DISCOVER FILES
        # =========================================================
        image_extensions = (
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
        )

        image_files = [
            f for f in os.listdir(images_dir)
            if f.lower().endswith(image_extensions)
        ]

        image_files.sort()

        self.samples = []
        for image_file in image_files:
            stem = osp.splitext(image_file)[0]
            image_path = osp.join(
                images_dir,
                image_file,
            )
            if labels_dir is not None:
                label_path = None
                possible_labels = [
                    stem + ".png",
                    stem + ".jpg",
                ]
                for candidate in possible_labels:
                    candidate_path = osp.join(
                        labels_dir,
                        candidate,
                    )
                    if osp.exists(candidate_path):
                        label_path = candidate_path
                        break

                if label_path is None:
                    continue
            else:
                label_path = None

            self.samples.append((image_path, label_path))

        # =========================================================
        # PERSON-ONLY FILTER (dataset_name == "cocostuff_person")
        # =========================================================
#        if dataset_name == "cocostuff_person":
#            if mode == "train":
#              split = "train"
#            elif mode == "quantization":
#              split = "quantization"
#            else:
#              split = "val"
        if dataset_name == "cocostuff_person" and mode == "predict":
            # predict runs on arbitrary user images with no labels: never filter.
            print("[CocoStuffDataset] person filter skipped for predict mode")

        elif dataset_name == "cocostuff_person" and mode == "quantization" \
                and not quantization_uses_train:
            # A separate quantization_path holds its own images with no labels;
            # the train list filenames won't match, so skip filtering.
            print("[CocoStuffDataset] person filter skipped for custom "
                  "quantization_path")
            
        elif dataset_name == "cocostuff_person":
            # Cached lists are per-split; quantization reuses the train images,
            # test has its own annotations, so it gets its own list.
            if mode in ("train"):
                split = "train"
            elif mode in ("quantization") and quantization_uses_train:
                split = "train"
            elif mode in ("quantization") and not quantization_uses_train:
                split = "quantization"        
            elif mode in ("val", "valid"):
                split = "val"
            else:  # test
                split = "test"

            lists_dir = getattr(cfg.dataset, "person_lists_dir", None) or _DEFAULT_PERSON_LISTS_DIR
            list_path = osp.join(lists_dir, f"person_{split}.txt")

            before = len(self.samples)

            if osp.isfile(list_path):
                # Cached list of person-containing images (fast path).
                with open(list_path) as f:
                    keep = {line.strip() for line in f if line.strip()}
                self.samples = [
                    s for s in self.samples
                    if osp.splitext(osp.basename(s[0]))[0] in keep
                ]
                print(f"[CocoStuffDataset] person-filtered via list "
                      f"{before} -> {len(self.samples)} samples ({list_path})")

            elif self.labels_dir is not None:
                # On-the-fly: keep images whose annotation contains the person id,
                # then cache the result to list_path for subsequent runs.
                print(f"[CocoStuffDataset] person list not found; scanning "
                      f"{before} annotations for person id {_PERSON_RAW_ID} "
                      f"(one-time, may be slow on train) ...")
                self.samples = [
                    s for s in self.samples if _annotation_has_person(s[1])
                ]
                print(f"[CocoStuffDataset] person-filtered via scan "
                      f"{before} -> {len(self.samples)} samples")
                try:
                    os.makedirs(lists_dir, exist_ok=True)
                    with open(list_path, "w") as f:
                        for img_path, _ in self.samples:
                            f.write(osp.splitext(osp.basename(img_path))[0] + "\n")
                    print(f"[CocoStuffDataset] cached person list -> {list_path}")
                except OSError as exc:
                    print(f"[CocoStuffDataset] could not cache person list ({exc})")

            else:
                # No labels to scan (e.g. predict/quantization) and no cached list.
                print("[CocoStuffDataset] person filter skipped "
                      "(no labels to scan and no cached list); using all samples")

        # =========================================================
        # DATASET SPLIT
        # =========================================================
        if mode == "quantization":
            quantization_split = getattr(cfg.dataset, "quantization_split", 1.0) # this doesnt work as expected, it gives None when its not set in the config
            if quantization_split and 0 < quantization_split < 1.0:
                num_samples = max(1, int(len(self.samples) * quantization_split))
                self.samples = self.samples[:num_samples]

        assert len(self.samples) > 0, \
            f"No samples found in {images_dir}"

        print(
            f"[CocoStuffDataset] "
            f"mode={mode} "
            f"samples={len(self.samples)}"
        )

        # =========================================================
        # TRANSFORMS
        # =========================================================
        self.to_tensor = T.ToTensor(
            mean=tuple(cfg.preprocessing.mean),
            std=tuple(cfg.preprocessing.std),
        )
        
        image_size = getattr(cfg.model, "input_shape", 640)
        if not isinstance(image_size, int):
                image_size = int(image_size[-1])
        if mode == "train":
            self.transform = T.TransformationTrain(
                scales=cfg.dataset.scales,
                cropsize=tuple([image_size,image_size]),
            )

        else:
            self.transform = T.TransformationVal(
                size=(image_size, image_size),
            )
            #self.transform = T.TransformationVal()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, label_path = self.samples[idx]

        # =========================================================
        # LOAD IMAGE
        # =========================================================
        image = cv2.imread(image_path)
        if image is None:
            raise RuntimeError(
                f"Failed to read image: {image_path}"
            )
        image = image[:, :, ::-1].copy()

        # =========================================================
        # LOAD LABEL
        # =========================================================
        if label_path is not None:
            label = cv2.imread(
                label_path,
                0,
            )
            if label is None:
                raise RuntimeError(f"Failed to read label: {label_path}")
            if self.lb_map is not None:
                label = self.convert_labels(label)
        else:
            label = np.zeros(image.shape[:2],dtype=np.uint8,)

        # =========================================================
        # AUGMENTATION
        # =========================================================
        sample = dict(
            im=image,
            lb=label,
        )

        sample = self.transform(sample)
        sample = self.to_tensor(sample)
        image = sample["im"]
        label = sample["lb"]
        
        if self.mode == "predict":
            return image.detach(), image_path
        
        if label is not None:
            label = label.unsqueeze(0)

        return image.detach(), label.detach()

    def convert_labels(self, label):
        temp = label.copy()
        label.fill(self.lb_ignore)
        for raw_id, train_id in self.lb_map.items():
            label[temp == raw_id] = train_id

        return label