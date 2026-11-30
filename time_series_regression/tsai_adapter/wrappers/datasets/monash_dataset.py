# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.dataset_registry import DATASET_WRAPPER_REGISTRY
from time_series_regression.tsai_adapter.src.datasets._monash_loader import (
    _install_zenodo_user_agent,
    _prepare_monash_regression_data,
    _build_monash_quantization_dl,
)


@DATASET_WRAPPER_REGISTRY.register(
    framework="torch",
    dataset_name="tsai_monash",
    use_case="time_series_regression",
)
def get_monash_dataset(cfg):
    """Load a Monash Time Series Regression Archive dataset.

    Downloads the dataset from Zenodo if not cached locally, then builds
    tsai dataloaders from the (X, y, splits) arrays.

    Args:
        cfg: Parsed runtime configuration object.  ``cfg.dataset.dataset_id``
            must be a valid Monash dataset identifier (e.g. ``"FloodModeling1"``).

    Returns:
        dict: Keys ``"X"``, ``"y"``, ``"splits"``, ``"train"``, ``"valid"``,
            ``"test"``, ``"quantization"``, and ``"predict"``.
    """
    dataset_id = cfg.dataset.dataset_id
    data = _prepare_monash_regression_data(cfg, dataset_id)
    dls = data.dls
    train_dl = getattr(dls, "train", None)
    valid_dl = getattr(dls, "valid", None)
    quantization_dl = _build_monash_quantization_dl(cfg, data, train_dl)

    return {
        "X": data.X,
        "y": data.y,
        "splits": data.splits,
        "train": train_dl,
        "valid": valid_dl,
        "test": valid_dl,
        "quantization": quantization_dl,
        "predict": valid_dl,
    }
