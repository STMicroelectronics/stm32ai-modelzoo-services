# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Single-file CSV loader for the TSC tsai pipeline.

Each row of the CSV file is one sample: one class-label column (``dataset.target``,
name or 0-based position, default ``-1`` = last column) and the flattened
time-series values in the remaining columns (UCR-like layout). An optional header row is
auto-detected. Samples are unflattened with an einops ``dataset.reshape_pattern``
(default: univariate, ``"n t -> n 1 t"``).

Exported symbols
----------------
* _load_single_csv_split
"""

from __future__ import annotations

import csv as csv_module
from pathlib import Path

import numpy as np
from einops import rearrange


def _read_csv_rows(file_path: Path) -> list[list[str]]:
    """Read every non-empty row of a CSV file as a list of raw string cells."""
    with open(file_path, "r", newline="", encoding="utf-8") as handle:
        rows = [row for row in csv_module.reader(handle) if row]
    if not rows:
        raise ValueError(f"CSV file `{file_path}` is empty.")
    return rows


def _is_float(cell: str) -> bool:
    try:
        float(cell)
        return True
    except ValueError:
        return False


def _load_single_csv_split(
    file_path: Path,
    target: str | int | None,
    reshape_pattern: str | None,
    reshape_axes: dict[str, int] | None,
    split_name: str,
    require_targets: bool,
) -> dict:
    """Load one split from a single CSV file (one sample per row).

    Args:
        file_path: Path to the ``.csv`` file.
        target: Label column name or 0-based position (negative allowed), or
            ``None`` when this file has no label column.
        reshape_pattern: einops pattern unflattening each row into ``(C, L)``, e.g.
            ``"n (c t) -> n c t"``. Defaults to univariate ``"n t -> n 1 t"``.
        reshape_axes: Axis sizes for ``reshape_pattern`` (at most one axis may be inferred).
        split_name: Human-readable split label used in error messages.
        require_targets: When ``True``, raise if no label column is resolved.

    Returns:
        dict: ``{"X": ndarray (N, C, L), "y": ndarray | None}`` (raw, unencoded labels).

    Raises:
        ValueError: On malformed input, unresolvable label column, or a missing label column when required.
    """
    if isinstance(target, (list, tuple)):
        raise ValueError("`dataset.target` must be a single label column for classification.")

    rows = _read_csv_rows(file_path)
    n_cols = len(rows[0])

    label_index = None
    if target is not None:
        if isinstance(target, str):
            header = rows[0]
            if target not in header:
                raise ValueError(
                    f"Label column `{target}` not found in `{file_path}` (split `{split_name}`). "
                    f"Available columns: {header}"
                )
            label_index = header.index(target)
            has_header = True
        else:
            label_index = int(target) + n_cols if int(target) < 0 else int(target)
            if not 0 <= label_index < n_cols:
                raise ValueError(
                    f"`dataset.target` position {target} is out of range for split `{split_name}` ({n_cols} columns)."
                )
            has_header = any(not _is_float(c) for i, c in enumerate(rows[0]) if i != label_index)
    else:
        has_header = any(not _is_float(c) for c in rows[0])
    if require_targets and label_index is None:
        raise ValueError(f"Split `{split_name}` requires a label column. Please check `dataset.target`.")

    data_rows = rows[1:] if has_header else rows
    if not data_rows:
        raise ValueError(f"CSV file `{file_path}` (split `{split_name}`) has a header but no data rows.")

    feature_cols = [i for i in range(n_cols) if i != label_index]
    try:
        features = np.array([[row[i] for i in feature_cols] for row in data_rows], dtype=np.float64)
    except (ValueError, IndexError) as exc:
        raise ValueError(
            f"CSV file `{file_path}` (split `{split_name}`) contains non-numeric feature values "
            "or rows with an inconsistent number of columns."
        ) from exc
    y = np.array([row[label_index] for row in data_rows], dtype=object) if label_index is not None else None

    pattern = reshape_pattern or "n t -> n 1 t"
    axes = dict(reshape_axes) if reshape_axes else {}
    try:
        X = rearrange(features, pattern, **axes)
    except Exception as exc:
        raise ValueError(
            f"`dataset.reshape_pattern` `{pattern}` (axes={axes}) cannot reshape the {features.shape[1]} "
            f"feature columns of split `{split_name}`: {exc}"
        ) from exc
    if X.ndim != 3:
        raise ValueError(f"`dataset.reshape_pattern` must produce a (N, C, L) array; got shape {X.shape}.")
    return {"X": X, "y": y}
