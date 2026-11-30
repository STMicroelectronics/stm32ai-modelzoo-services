# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/


from semantic_segmentation.pt.src.datasets.cocostuff_dataset import (
    CocoStuffDataset,
)

DATASET_FACTORY = {
    "cocostuff": CocoStuffDataset,
    "cocostuff_person": CocoStuffDataset,
    "custom": CocoStuffDataset,
}