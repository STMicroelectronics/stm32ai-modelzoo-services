# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.dataset_registry import DATASET_WRAPPER_REGISTRY
from time_series_classification.tsai_adapter.src.datasets.classification_dataset import _load_classification_data

__all__ = ["get_ucr_dataset", "get_npz_dataset", "get_csv_dataset"]


@DATASET_WRAPPER_REGISTRY.register(
    framework="torch",
    dataset_name="tsai_ucr",
    use_case="time_series_classification",
)
def get_ucr_dataset(cfg):
    """Load a tsai univariate or multivariate classification dataset (UCR/UEA archive).

    The dataset named by ``cfg.dataset.dataset_id`` is read from ``cfg.dataset.dataset_path``
    or downloaded. The official TRAIN split provides the training/validation data and the
    official TEST split the test data.

    Args:
        cfg: Parsed runtime configuration object.

    Returns:
        dict: Keys ``"X"``, ``"y"``, ``"splits"``, ``"classes"``, ``"train"``, ``"valid"``,
            ``"test"``, ``"quantization"``, and ``"predict"``.
    """
    return _load_classification_data(cfg)


@DATASET_WRAPPER_REGISTRY.register(
    framework="torch",
    dataset_name="tsai_npz",
    use_case="time_series_classification",
)
def get_npz_dataset(cfg):
    """Load a time series classification dataset from NPZ split files.

    Expects ``cfg.dataset.training_path``, ``validation_path``, ``test_path``,
    ``quantization_path`` and/or ``prediction_path`` to point to ``.npz`` files holding the
    samples ``X`` of shape ``(N, C, L)`` and their class labels ``y``.

    Args:
        cfg: Parsed runtime configuration object.

    Returns:
        dict: Same keys as :func:`get_ucr_dataset`.
    """
    return _load_classification_data(cfg)


@DATASET_WRAPPER_REGISTRY.register(
    framework="torch",
    dataset_name="tsai_csv",
    use_case="time_series_classification",
)
def get_csv_dataset(cfg):
    """Load a time series classification dataset from single-file CSV splits.

    Expects the ``*_path`` attributes to point to ``.csv`` files with one sample per row: the
    class label column is ``cfg.dataset.target`` and the other columns are the series values,
    unflattened with ``cfg.dataset.reshape_pattern``.

    Args:
        cfg: Parsed runtime configuration object.

    Returns:
        dict: Same keys as :func:`get_ucr_dataset`.
    """
    return _load_classification_data(cfg)
