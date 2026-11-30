# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""NPZ file loader for the TSR tsai pipeline.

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
) -> dict | None:
    """Load a pre-windowed dataset from a ``.npz`` archive.

    The archive is expected to contain at least one array (features) and
    optionally a second array (targets).  Arrays are accessed by position:
    the first key is ``X``, the second (if present) is ``y``.

    Args:
        file_path: Path to the ``.npz`` file.
        split_name: Human-readable split label used in error messages.
        require_targets: When ``True``, raise if no target array is found.

    Returns:
        dict: ``{"X": ndarray, "y": ndarray | None}``

    Raises:
        ValueError: If the archive contains no arrays, or if targets are
            required but absent.
    """
    X = None
    y = None
    with np.load(file_path, allow_pickle=True) as data:
        keys = list(data.files)
        x_key = keys[0] if keys else None
        y_key = keys[1] if len(keys) > 1 else None
        if x_key is None:
            raise ValueError(f"No input array found in {file_path}")
        X = np.asarray(data[x_key])
        y = np.asarray(data[y_key]) if y_key is not None else None
    if require_targets and y is None:
        raise ValueError(
            f"Split `{split_name}` requires targets. Please check `{file_path}`"
        )
    return {"X": X, "y": y}
