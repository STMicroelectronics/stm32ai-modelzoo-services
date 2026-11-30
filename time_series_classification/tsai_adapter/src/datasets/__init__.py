# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from .classification_dataset import TsaiClassificationDataset, _load_classification_data
from ._ucr_loader import get_ucr_dataset_list, resolve_ucr_dataset_name

__all__ = [
    "TsaiClassificationDataset",
    "_load_classification_data",
    "get_ucr_dataset_list",
    "resolve_ucr_dataset_name",
]
