# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""NPZ file loader for the TSC tsai pipeline.

Exported symbols
----------------
* _load_npz_split
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _load_npz_split(
    file_path: Path,
    split_name: str,
    require_targets: bool,
) -> dict:
    """Load a split from a ``.npz`` archive.

    Arrays are looked up by name (``X``/``y``, case-insensitive) and otherwise by
    position: the first array holds the samples, the second (if present) the class labels.
    Samples must have shape ``(N, C, L)`` (a ``(N, L)`` array is treated as univariate).
    Labels may be integers or strings.

    Args:
        file_path: Path to the ``.npz`` file.
        split_name: Human-readable split label used in error messages.
        require_targets: When ``True``, raise if no label array is found.

    Returns:
        dict: ``{"X": ndarray (N, C, L), "y": ndarray | None}`` (raw, unencoded labels).

    Raises:
        ValueError: If the archive contains no arrays, has unsupported dimensions,
            or if labels are required but absent.
    """
    with np.load(file_path, allow_pickle=True) as data:
        keys = list(data.files)
        if not keys:
            raise ValueError(f"No input array found in {file_path}")
        lowered = {key.lower(): key for key in keys}
        x_key = lowered.get("x", keys[0])
        y_key = lowered.get("y")
        if y_key is None:
            remaining = [key for key in keys if key != x_key]
            y_key = remaining[0] if remaining else None
        X = np.asarray(data[x_key])
        y = np.asarray(data[y_key]) if y_key is not None else None

    if X.ndim == 2:
        X = X[:, np.newaxis, :]
    if X.ndim != 3:
        raise ValueError(
            f"Split `{split_name}` in `{file_path}` must contain samples of shape (N, C, L); got {X.shape}."
        )
    if require_targets and y is None:
        raise ValueError(f"Split `{split_name}` requires class labels. Please check `{file_path}`")
    if y is not None and len(y) != len(X):
        raise ValueError(
            f"Split `{split_name}` in `{file_path}`: {len(X)} samples but {len(y)} labels."
        )
    return {"X": X, "y": y}
