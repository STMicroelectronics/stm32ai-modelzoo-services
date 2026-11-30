# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os.path as osp

import cv2
from torch.utils.data import Dataset


class BaseDataset(Dataset):
    def __init__(
        self,
        image_root,
        annotation_path,
        transform=None,
        mode="train",
    ):
        super().__init__()

        self.mode = mode
        self.transform = transform
        self.lb_ignore = -100
        self.lb_map = None
        self.image_paths = []
        self.label_paths = []

        with open(annotation_path, "r") as file:
            pairs = file.read().splitlines()

        for pair in pairs:
            image_path, label_path = pair.split(",")
            self.image_paths.append(osp.join(image_root, image_path))
            self.label_paths.append(osp.join(image_root, label_path))
        assert len(self.image_paths) == len(self.label_paths)
        self.length = len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        label_path = self.label_paths[index]
        image, label = self.get_image(image_path, label_path)
        if self.lb_map is not None:
            label = self.lb_map[label]
        sample = {"im": image, "lb": label}

        if self.transform is not None:
            sample = self.transform(sample)

        sample = self.to_tensor(sample)
        image = sample["im"]
        label = sample["lb"]

        return (image.detach(), label.unsqueeze(0).detach())

    def get_image(self, image_path, label_path):
        image = cv2.imread(image_path)[:, :, ::-1].copy()
        label = cv2.imread(label_path, 0)

        return image, label

    def __len__(self):
        return self.length
    