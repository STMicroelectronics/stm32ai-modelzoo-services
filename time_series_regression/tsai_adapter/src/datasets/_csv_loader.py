# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Single-file CSV loader for the TSR tsai pipeline.

Supports two per-split layouts, selected via ``dataset.csv_layout``:

* ``"long"`` (default) — rows are timesteps, columns are channels (+ target).
  Continuous data; requires ``preprocessing.window_length`` downstream, exactly
  like the DatasetFactory folder loader (:mod:`._datasetfactory_loader`).
* ``"wide"`` — rows are samples, each row is one flattened, pre-windowed
  sample (analogous to NPZ but as CSV). Unflattening each row into its
  per-sample shape uses a mandatory einops ``dataset.reshape_pattern``.

The header row is optional and auto-detected (a row is a header as soon as one
cell fails to parse as a float). Target column(s) are selected via the unified
``dataset.target``, which accepts column name(s) (header required) or integer
position(s) (0-based, negative indices allowed, e.g. ``-1`` = last column).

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


def _is_header_row(row: list[str]) -> bool:
    """A row is a header as soon as one cell fails to parse as a float."""
    for cell in row:
        try:
            float(cell)
        except ValueError:
            return True
    return False


def _resolve_column_indices(
    values: list,
    column_names: list[str] | None,
    n_cols: int,
    label: str,
    split_name: str,
) -> list[int]:
    """Resolve a list of column names and/or integer positions to 0-based indices.

    Shared by ``dataset.target`` and ``dataset.sensors_to_use`` — both accept column
    name(s) (header required) or integer position(s) (0-based, negative indices
    allowed, e.g. ``-1`` = last column).

    Args:
        values: Column names and/or integer positions to resolve.
        column_names: Header names, or ``None`` if no header was detected.
        n_cols: Total number of columns in the file.
        label: Config attribute name used in error messages (e.g. ``"dataset.target"``).
        split_name: Human-readable split label used in error messages.

    Returns:
        list[int]: Resolved 0-based column indices, in the order given.

    Raises:
        ValueError: On mixed name/position lists, unresolvable names, or
            out-of-range positions.
    """
    if not values:
        return []
    is_name = isinstance(values[0], str)
    if any(isinstance(v, str) != is_name for v in values):
        raise ValueError(
            f"`{label}` mixes column names and positions for split `{split_name}`: {values}. "
            "Use either all names or all integer positions."
        )
    indices: list[int] = []
    if is_name:
        if column_names is None:
            raise ValueError(
                f"`{label}` uses column name(s) {values} for split `{split_name}`, but no header row "
                "was detected in the CSV file. Use integer column position(s) instead "
                "(e.g. `-1` for the last column), or add a header row."
            )
        for name in values:
            if name not in column_names:
                raise ValueError(
                    f"Column `{name}` not found for `{label}` in split `{split_name}`. "
                    f"Available columns: {column_names}"
                )
            indices.append(column_names.index(name))
    else:
        for position in values:
            index = int(position) + n_cols if int(position) < 0 else int(position)
            if not (0 <= index < n_cols):
                raise ValueError(
                    f"`{label}` position {position} is out of range for split `{split_name}` "
                    f"({n_cols} columns)."
                )
            indices.append(index)
    return indices


def _resolve_target_indices(
    target: str | int | list,
    column_names: list[str] | None,
    n_cols: int,
    split_name: str,
) -> list[int]:
    """Resolve ``dataset.target`` to a list of 0-based column indices.

    Args:
        target: Column name(s) or integer position(s), or ``None``/empty for
            "no target column in this file".
        column_names: Header names, or ``None`` if no header was detected.
        n_cols: Total number of columns in the file.
        split_name: Human-readable split label used in error messages.

    Returns:
        list[int]: Resolved 0-based column indices (empty when ``target`` is
            ``None``).

    Raises:
        ValueError: On mixed name/position lists, unresolvable names, or
            out-of-range positions.
    """
    if not target and target != 0:
        return []
    targets = list(target) if isinstance(target, list) else [target]
    return _resolve_column_indices(targets, column_names, n_cols, "dataset.target", split_name)


def _load_single_csv_split(
    file_path: Path,
    csv_layout: str,
    target: str | int | list,
    sensors_to_use: list[str],
    reshape_pattern: str | None,
    reshape_axes: dict[str, int] | None,
    split_name: str,
    require_targets: bool,
) -> dict | None:
    """Load one split from a single CSV file, ``long`` or ``wide`` layout.

    Args:
        file_path: Path to the ``.csv`` file.
        csv_layout: ``"long"`` (rows=timesteps, columns=channels) or
            ``"wide"`` (rows=samples, each row a flattened pre-windowed sample).
        target: Column name(s) or integer position(s) selecting the target(s),
            or ``None``/empty when this file has no target column at all.
        sensors_to_use: Ordered list of column names and/or integer positions
            restricting/ordering feature columns — ``long`` layout only.
        reshape_pattern: Mandatory for ``wide`` layout — einops pattern that
            unflattens each row into its per-sample shape, e.g.
            ``"n (c t) -> n c t"``. Ignored for ``long`` layout.
        reshape_axes: Axis sizes for ``reshape_pattern`` — at most one axis may
            be left for einops to infer from the row length.
        split_name: Human-readable split label used in error messages.
        require_targets: When ``True``, raise if no target column is resolved.

    Returns:
        dict: ``{"X": ndarray, "y": ndarray | None}``, plus ``"is_continuous": True``
            for ``long`` layout (continuous data awaiting windowing).

    Raises:
        ValueError: On malformed input, unresolvable columns, a `reshape_pattern`
            missing in `wide` layout, or `sensors_to_use`/`reshape_pattern` used
            with the layout they don't apply to.
    """
    rows = _read_csv_rows(file_path)
    header = rows[0] if _is_header_row(rows[0]) else None
    data_rows = rows[1:] if header is not None else rows
    if not data_rows:
        raise ValueError(f"CSV file `{file_path}` (split `{split_name}`) has a header but no data rows.")

    n_cols = len(data_rows[0])
    try:
        data = np.array(data_rows, dtype=np.float64)
    except ValueError as exc:
        raise ValueError(
            f"CSV file `{file_path}` (split `{split_name}`) contains non-numeric data outside the header row, "
            "or rows with an inconsistent number of columns."
        ) from exc

    target_indices = _resolve_target_indices(target, header, n_cols, split_name)
    if require_targets and not target_indices:
        raise ValueError(
            f"Split `{split_name}` requires a target. Set `dataset.target` in your configuration file."
        )

    if csv_layout == "wide" and sensors_to_use:
        raise ValueError(
            f"`dataset.sensors_to_use` is not applicable to `csv_layout: wide` (split `{split_name}`). "
            "Wide-layout feature columns are every non-target column, unflattened via `dataset.reshape_pattern`."
        )
    if csv_layout == "long" and reshape_pattern:
        raise ValueError(
            f"`dataset.reshape_pattern` is not applicable to `csv_layout: long` (split `{split_name}`). "
            "It only describes how to unflatten a `wide`-layout row."
        )

    feature_indices = [i for i in range(n_cols) if i not in target_indices]
    if csv_layout == "long" and sensors_to_use:
        feature_indices = _resolve_column_indices(
            list(sensors_to_use), header, n_cols, "dataset.sensors_to_use", split_name
        )

    if not feature_indices:
        raise ValueError(
            f"No feature columns left in `{file_path}` (split `{split_name}`) after excluding the target column(s)."
        )

    X_raw = data[:, feature_indices].astype(np.float32)
    y: np.ndarray | None = None
    if target_indices:
        y = data[:, target_indices].astype(np.float32)
        if y.shape[1] == 1:
            y = y[:, 0]

    if csv_layout == "wide":
        if not reshape_pattern:
            raise ValueError(
                f"`csv_layout: wide` requires `dataset.reshape_pattern` for split `{split_name}` — it is the "
                "only way to describe how each row unflattens into a per-sample shape. "
                "See README_DATASETS.md for worked examples."
            )
        try:
            X = rearrange(X_raw, reshape_pattern, **(reshape_axes or {}))
        except Exception as exc:
            raise ValueError(
                f"Unable to apply `dataset.reshape_pattern` to split `{split_name}`. Received row length "
                f"{X_raw.shape[1]}, pattern `{reshape_pattern}`, and axes {reshape_axes or {}}."
            ) from exc
        X = np.asarray(X, dtype=np.float32)
        # A pattern may turn each row into several samples (e.g. "n (s v t) -> (n s) v t"),
        # in which case the target is repeated so every sample keeps its row's value.
        samples_per_row, remainder = divmod(X.shape[0], X_raw.shape[0])
        if remainder != 0:
            raise ValueError(
                f"`dataset.reshape_pattern` produced {X.shape[0]} samples from {X_raw.shape[0]} rows in split "
                f"`{split_name}`, which isn't a whole multiple. Check `dataset.reshape_axes`."
            )
        if samples_per_row != 1 and y is not None:
            y = np.repeat(y, samples_per_row, axis=0)
        return {"X": X, "y": y}

    return {"X": X_raw, "y": y, "is_continuous": True}
