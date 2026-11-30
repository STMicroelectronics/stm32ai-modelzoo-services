# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""tsai UCR/UEA classification dataset loader for the TSC tsai pipeline.

Handles every univariate and multivariate time series classification dataset
known to tsai (``tsai.data.external.UCR_list``): the data are read from the
local ``dataset.dataset_path`` cache when present and downloaded otherwise.

Exported symbols
----------------
* get_ucr_dataset_list
* resolve_ucr_dataset_name
* _load_ucr_data
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np
from omegaconf import DictConfig
from tsai.data import external as tsai_external


def get_ucr_dataset_list() -> list[str]:
    """Return the names of all tsai univariate and multivariate classification datasets."""
    return list(tsai_external.UCR_list)


def resolve_ucr_dataset_name(name: str) -> str | None:
    """Return the canonical tsai name of a classification dataset (case-insensitive), or ``None``."""
    lowered = str(name).lower()
    return next((n for n in tsai_external.UCR_list if n.lower() == lowered), None)


def _install_download_user_agent() -> None:
    """Install a default User-Agent for urllib-based downloads."""
    user_agent = os.getenv("TSAI_USER_AGENT", "stm32ai-modelzoo-services/time_series_classification")
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", user_agent), ("Accept", "*/*")]
    urllib.request.install_opener(opener)


def _fill_missing_values(X: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaNs (missing values / padding of unequal-length series) per channel.

    Leading and trailing NaNs take the nearest finite value; a channel with no finite value is set to 0.
    """
    nan_rows = np.flatnonzero(np.isnan(X).reshape(X.shape[0] * X.shape[1], -1).any(axis=1))
    if nan_rows.size == 0:
        return X
    X = X.copy()
    flat = X.reshape(X.shape[0] * X.shape[1], X.shape[2])
    positions = np.arange(X.shape[2])
    for row in nan_rows:
        finite = np.isfinite(flat[row])
        flat[row] = np.interp(positions, positions[finite], flat[row][finite]) if finite.any() else 0.0
    print(f"[INFO] : Interpolated missing values in {nan_rows.size} series.")
    return X


def _load_ucr_data(cfg: DictConfig, dataset_id: str) -> dict:
    """Load a UCR/UEA dataset from the local cache or download it.

    Args:
        cfg: Parsed runtime configuration (uses ``cfg.dataset.dataset_path``).
        dataset_id: Canonical tsai dataset name (e.g. ``"ECG200"`` or ``"BasicMotions"``).

    Returns:
        dict: ``{"train": {"X", "y"}, "test": {"X", "y"}}`` with ``X`` of shape ``(N, C, L)``
            and raw (unencoded) labels. ``train`` and ``test`` are the official dataset splits.

    Raises:
        ValueError: If the dataset can neither be found locally nor downloaded.
    """
    dataset_root = Path(cfg.dataset.dataset_path) / dataset_id
    print(f"[INFO] : Dataset id: {dataset_id}")
    print(f"[INFO] : Dataset root: {dataset_root}")
    _install_download_user_agent()
    X_train, y_train, X_test, y_test = tsai_external.get_UCR_data(
        dataset_id,
        path=str(cfg.dataset.dataset_path),
        parent_dir="",
        on_disk=False,
        split_data=True,
        force_download=False,
        verbose=False,
    )
    if X_train is None or X_test is None:
        raise ValueError(
            f"Could not load classification dataset `{dataset_id}`: it was not found in `{dataset_root}` "
            "and could not be downloaded. Check your internet connection, or place the dataset files "
            f"(`{dataset_id}_TRAIN.ts` and `{dataset_id}_TEST.ts`) in that folder."
        )
    X_train = _fill_missing_values(np.asarray(X_train, dtype=np.float32))
    X_test = _fill_missing_values(np.asarray(X_test, dtype=np.float32))
    return {
        "train": {"X": X_train, "y": np.asarray(y_train)},
        "test": {"X": X_test, "y": np.asarray(y_test)},
    }
