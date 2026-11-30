# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.dataset_registry import DATASET_WRAPPER_REGISTRY
from time_series_regression.tsai_adapter.src.datasets import TsaiRegressionDataset


@DATASET_WRAPPER_REGISTRY.register(
    framework="torch",
    dataset_name="tsai_regression",
    use_case="time_series_regression",
)

def get_regression_dataset(cfg):
    """Load and return the regression dataset for the given configuration.

    Args:
        cfg: Parsed runtime configuration object

    Returns:
        dict: Dataloader dictionary produced by :class:`TsaiRegressionDataset`
    """
    return TsaiRegressionDataset(cfg).load()