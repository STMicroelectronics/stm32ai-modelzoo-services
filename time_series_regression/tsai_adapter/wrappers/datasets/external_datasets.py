# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.dataset_registry import DATASET_WRAPPER_REGISTRY
from time_series_regression.tsai_adapter.src.datasets.regression_dataset import _load_non_monash_regression_data


@DATASET_WRAPPER_REGISTRY.register(
    framework="torch",
    dataset_name="tsai_npz",
    use_case="time_series_regression",
)
def get_npz_dataset(cfg):
    """Load a time series regression dataset from NPZ split files.

    Expects ``cfg.dataset.training_path``, ``cfg.dataset.validation_path``,
    ``cfg.dataset.test_path`` and/or ``cfg.dataset.quantization_path`` to point
    to ``.npz`` files produced by the dataset preparation pipeline.

    Args:
        cfg: Parsed runtime configuration object.

    Returns:
        dict: Keys ``"X"``, ``"y"``, ``"splits"``, ``"train"``, ``"valid"``,
            ``"test"``, ``"quantization"``, and ``"predict"``.
    """
    return _load_non_monash_regression_data(cfg)


@DATASET_WRAPPER_REGISTRY.register(
    framework="torch",
    dataset_name="tsai_csv",
    use_case="time_series_regression",
)
def get_csv_dataset(cfg):
    """Load a time series regression dataset from single-file CSV splits.

    Expects ``cfg.dataset.training_path``, ``cfg.dataset.validation_path``,
    ``cfg.dataset.test_path`` and/or ``cfg.dataset.quantization_path`` to point
    to plain ``.csv`` files, one per split (``long`` or ``wide`` layout, see
    ``cfg.dataset.csv_layout``). Target column(s) are selected via
    ``cfg.dataset.target``; feature columns via ``cfg.dataset.sensors_to_use``
    (``long`` layout with a header only).

    Args:
        cfg: Parsed runtime configuration object.

    Returns:
        dict: Keys ``"X"``, ``"y"``, ``"splits"``, ``"train"``, ``"valid"``,
            ``"test"``, ``"quantization"``, and ``"predict"``.
    """
    return _load_non_monash_regression_data(cfg)


@DATASET_WRAPPER_REGISTRY.register(
    framework="torch",
    dataset_name="tsai_datasetfactory",
    use_case="time_series_regression",
)
def get_datasetfactory_dataset(cfg):
    """Load a time series regression dataset from DatasetFactory folder splits.

    Expects ``cfg.dataset.training_path`` (and optionally other ``*_path``
    attributes) to point to a DatasetFactory session root directory containing
    per-session CSV sub-folders.

    Args:
        cfg: Parsed runtime configuration object.

    Returns:
        dict: Keys ``"X"``, ``"y"``, ``"splits"``, ``"train"``, ``"valid"``,
            ``"test"``, ``"quantization"``, and ``"predict"``.
    """
    return _load_non_monash_regression_data(cfg)
