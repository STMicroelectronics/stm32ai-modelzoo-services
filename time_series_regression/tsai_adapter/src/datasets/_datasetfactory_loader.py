# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""DatasetFactory CSV and folder loaders for the TSR tsai pipeline.

DatasetFactory exports one CSV file per sensor.  Each file has:
  - A header row with column names.
  - A first column containing timestamps in seconds.
  - One or more numeric data columns.

Folder mode supports two layouts:

* **Multi-session** — the path is a directory containing one sub-directory per
  recording session.  Every session sub-directory must contain the sensor CSVs.
  Windowing is applied per-session so that no window ever spans a session boundary.

* **Single-session** — the path is a directory that contains the sensor CSV files
  directly (no sub-directories).  The directory itself is treated as one session.

Exported symbols
----------------
* _load_csv_split
* _load_folder_split
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ._common import _resample_to_grid, _apply_windowing, _finite_sample_mask


def _load_csv_split(
    paths: list[str],
    split_name: str,
    require_targets: bool,
    n_targets: int = 0,
    resampling_interpolation: str | None = None,
) -> dict | None:
    """Load multiple DatasetFactory CSV files and combine them into one bundle.

    Each CSV file must have:

    * A header row with column names.
    * A first column containing timestamps (seconds, used for alignment).
    * One or more numeric data columns.

    When ``resampling_interpolation`` is ``None`` (default), all CSVs must share
    the **same number of rows** (same sampling rate).  When a resampling method
    is specified, signals are automatically aligned to the densest time grid using
    either linear or zero-order-hold interpolation.

    The last ``n_targets`` paths in ``paths`` are treated as target CSVs.  The
    first non-time column of each target file is extracted and stacked into ``y``:

    * ``n_targets == 0`` → ``y`` is ``None``.
    * ``n_targets == 1`` → ``y`` shape ``(T,)`` (single-target).
    * ``n_targets >= 2`` → ``y`` shape ``(T, n_targets)`` (multi-target).

    The returned bundle contains ``X`` of shape ``(T, C)`` (continuous time
    series) and optionally ``y``.  Windowing and NaN removal are applied
    downstream (after windowing) rather than at the timestep level here.

    Args:
        paths: Ordered list of CSV file paths.  Feature CSVs first, then
            ``n_targets`` target CSVs last.
        split_name: Human-readable split label for error messages.
        require_targets: When ``True``, raise if no target is available.
        n_targets: Number of target CSVs at the end of ``paths`` (default 0).
        resampling_interpolation: ``"linear"``, ``"zero_order_hold"``, or
            ``None`` (strict same-rate mode).

    Returns:
        dict: ``{"X": ndarray (T, C), "y": ndarray (T,) | (T, n_targets) | None,
            "is_continuous": True}``

    Raises:
        ValueError: On empty paths, misaligned CSV files, or missing targets.
    """
    if not paths:
        return None

    if n_targets > 0:
        feature_paths = paths[:-n_targets]
        target_paths  = paths[-n_targets:]
    else:
        feature_paths = list(paths)
        target_paths  = []

    if not feature_paths:
        raise ValueError(
            f"Split `{split_name}` has no feature CSVs. "
            f"When n_targets={n_targets} at least {n_targets + 1} CSV files are required."
        )

    # ── Load all CSVs (timestamps preserved for alignment) ────────────────────
    def _read_csv(csv_path: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (timestamps, data_columns) for one CSV file."""
        raw = np.genfromtxt(csv_path, delimiter=",", skip_header=1, dtype=np.float64)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        return raw[:, 0], raw[:, 1:].astype(np.float32)

    feat_ts:   list[np.ndarray] = []
    feat_data: list[np.ndarray] = []
    for p in feature_paths:
        t, d = _read_csv(p)
        feat_ts.append(t)
        feat_data.append(d)

    # Load target CSVs — first non-time column from each
    tgt_ts_list:  list[np.ndarray] = []
    tgt_col_list: list[np.ndarray] = []
    for tp in target_paths:
        t, d = _read_csv(tp)
        tgt_ts_list.append(t)
        tgt_col_list.append(d[:, 0])

    # ── Build aligned feature + target arrays ─────────────────────────────────
    if resampling_interpolation is not None:
        # Reference grid = feature CSV with the most samples (highest frequency)
        ref_idx = int(np.argmax([len(t) for t in feat_ts]))
        t_ref = feat_ts[ref_idx]

        # Intersection time range to avoid extrapolation at boundaries
        all_ts = feat_ts + tgt_ts_list
        t_lo = max(float(np.min(t)) for t in all_ts)
        t_hi = min(float(np.max(t)) for t in all_ts)

        mask_ref = (t_ref >= t_lo) & (t_ref <= t_hi)
        t_ref_trim = t_ref[mask_ref]

        if len(t_ref_trim) < 2:
            raise ValueError(
                f"No overlapping time range found across all CSV files in split `{split_name}`. "
                "Ensure all CSV files cover the same recording period."
            )

        aligned: list[np.ndarray] = []
        for i, (t_src, data_src) in enumerate(zip(feat_ts, feat_data)):
            n_in  = len(t_src)
            resampled = _resample_to_grid(t_ref_trim, t_src, data_src, resampling_interpolation)
            aligned.append(resampled)
            n_out = len(t_ref_trim)
            if n_in != n_out:
                print(
                    f"[INFO] : `{os.path.basename(feature_paths[i])}` resampled from "
                    f"{n_in} to {n_out} timesteps using '{resampling_interpolation}'."
                )

        X_2d: np.ndarray = np.concatenate(aligned, axis=1)  # (T_ref, C_total)

        y_columns: list[np.ndarray] = []
        for i, (tgt_ts_i, tgt_col_i) in enumerate(zip(tgt_ts_list, tgt_col_list)):
            n_in  = len(tgt_ts_i)
            y_col = _resample_to_grid(t_ref_trim, tgt_ts_i, tgt_col_i, resampling_interpolation)
            y_columns.append(y_col)
            n_out = len(t_ref_trim)
            if n_in != n_out:
                print(
                    f"[INFO] : `{os.path.basename(target_paths[i])}` resampled from "
                    f"{n_in} to {n_out} timesteps using '{resampling_interpolation}'."
                )

    else:
        # ── Strict mode: all CSVs must have the same row count ─────────────────
        n_rows = len(feat_data[0])
        for i, (data_src, csv_path) in enumerate(zip(feat_data, feature_paths)):
            if len(data_src) != n_rows:
                raise ValueError(
                    f"CSV files have inconsistent row counts in split `{split_name}`. "
                    f"Expected {n_rows} rows, found {len(data_src)} in `{csv_path}`. "
                    "All CSV files must share the same number of rows (same sampling rate), "
                    "or set `preprocessing.resampling_interpolation` to align them automatically."
                )

        X_2d = np.concatenate(feat_data, axis=1)  # (T, C_total)

        y_columns = []
        for i, (tgt_ts_i, tgt_col_i) in enumerate(zip(tgt_ts_list, tgt_col_list)):
            if len(tgt_col_i) != n_rows:
                raise ValueError(
                    f"Target CSV `{os.path.basename(target_paths[i])}` has {len(tgt_col_i)} rows "
                    f"but feature CSVs have {n_rows} rows in split `{split_name}`. "
                    "The target CSV must be time-aligned with the features, "
                    "or set `preprocessing.resampling_interpolation` to align them automatically."
                )
            y_columns.append(tgt_col_i)

    # ── Build y array ──────────────────────────────────────────────────────────
    if len(y_columns) == 0:
        y: np.ndarray | None = None
    elif len(y_columns) == 1:
        y = y_columns[0]                          # shape (T,)
    else:
        y = np.stack(y_columns, axis=1)           # shape (T, n_targets)

    if require_targets and y is None:
        raise ValueError(
            f"Split `{split_name}` requires a target. "
            "Set `dataset.target_name` in your configuration file."
        )

    return {"X": X_2d, "y": y, "is_continuous": True}


def _load_folder_split(
    root_folder: str,
    sensors_to_use: list[str],
    target_name: str | list[str] | None,
    split_name: str,
    require_targets: bool,
    resampling_interpolation: str | None = None,
    window_length: int | None = None,
    overlap: float = 0.0,
    target_aggregation: str | None = None,
) -> dict | None:
    """Load all recording sessions from a root folder and concatenate them.

    The root folder must contain one or more immediate sub-directories, each
    representing a single data-acquisition session (e.g. a time-stamped export
    from DatasetFactory such as ``20260630_10_15_00_Exported``). The root folder 
    itself may also be treated as a single session if it contains the expected
    CSV files directly.

    Every session sub-directory must contain the CSV files named by
    *sensors_to_use* (feature channels) and optionally *target_name* (target).
    CSV filenames may be given with or without the ``.csv`` extension.

    When *window_length* is set, windowing is applied **per session** before
    concatenation so that no window ever spans across a session boundary.  The
    returned bundle is therefore already windowed (``is_continuous=False``), and
    the outer windowing loop in :func:`_load_non_monash_regression_data` will
    skip it automatically.

    Args:
        root_folder: Path to the directory containing session sub-directories.
        sensors_to_use: Ordered list of CSV base-names (with or without
            ``.csv``) to load as feature channels.  Every file must exist in
            every session folder.
        target_name: CSV base-name or list of CSV base-names for the target
            signal(s), or ``None`` when no target is needed for this split.
            Pass a list to enable multi-target regression (one target column
            per CSV file).
        split_name: Human-readable split label used in log and error messages.
        require_targets: When ``True``, raise if no target is available.
        resampling_interpolation: Forwarded to :func:`_load_csv_split`.
        window_length: Window size in timesteps.  When set, windowing is applied
            per session; ``None`` means no windowing (returns continuous data).
        overlap: Window overlap fraction in ``[0.0, 1.0)``.
        target_aggregation: Target reduction method for :func:`_apply_windowing`.

    Returns:
        dict: ``{"X": ndarray, "y": ndarray | None, "is_continuous": bool,
        "_folder_windowed": bool}`` where ``_folder_windowed`` is ``True`` when
        windowing was already applied (so the outer loop can skip it).

    Raises:
        ValueError: If the folder contains no sub-directories or sessions
            produce no samples.
        FileNotFoundError: If a required CSV file is missing in any session.
    """
    root = Path(root_folder)

    def _csv_name(name: str) -> str:
        """Append .csv if the name does not already end with it."""
        return name if name.lower().endswith(".csv") else f"{name}.csv"

    sessions = sorted([d for d in root.iterdir() if d.is_dir()])

    if not sessions:
        # ── Single-session fallback: the root itself contains CSV files ────────
        # If no sub-directories exist but the expected sensor CSV is present
        # directly in root, treat the root as a single recording session.
        first_sensor = sensors_to_use[0] if sensors_to_use else None
        if first_sensor and (root / _csv_name(first_sensor)).is_file():
            print(
                f"[INFO] : Split `{split_name}` — no session sub-directories found in "
                f"`{root_folder}`; treating the directory itself as a single session."
            )
            sessions = [root]
        else:
            raise ValueError(
                f"No session sub-directories found in `{root_folder}` "
                f"for split `{split_name}`. "
                "Each immediate sub-directory should represent one recording session, "
                "or place CSV files directly in this directory for single-session mode."
            )
    else:
        print(
            f"[INFO] : Split `{split_name}` — found {len(sessions)} session(s) "
            f"in `{root_folder}`."
        )

    windowed = window_length is not None
    all_X: list[np.ndarray] = []
    all_y: list[np.ndarray] = []

    for session_dir in sessions:
        # ── Build path list for this session ──────────────────────────────────
        feature_paths: list[str] = []
        for sensor in sensors_to_use:
            fp = session_dir / _csv_name(sensor)
            if not fp.is_file():
                raise FileNotFoundError(
                    f"Sensor CSV `{_csv_name(sensor)}` not found in session "
                    f"`{session_dir.name}` (split `{split_name}`).\n"
                    "Please check `dataset.sensors_to_use` in your configuration file."
                )
            feature_paths.append(str(fp))

        # ── Resolve target CSV names for this session ─────────────────────────
        target_names: list[str] = (
            list(target_name) if isinstance(target_name, list)
            else ([target_name] if target_name is not None else [])
        )
        n_targets = len(target_names)
        all_paths = list(feature_paths)
        for tn in target_names:
            tp = session_dir / _csv_name(tn)
            if not tp.is_file():
                raise FileNotFoundError(
                    f"Target CSV `{_csv_name(tn)}` not found in session "
                    f"`{session_dir.name}` (split `{split_name}`).\n"
                    "Please check `dataset.target_name` in your configuration file."
                )
            all_paths.append(str(tp))

        # ── Load this session ─────────────────────────────────────────────────
        bundle = _load_csv_split(
            all_paths,
            f"{split_name}/{session_dir.name}",
            require_targets,
            n_targets=n_targets,
            resampling_interpolation=resampling_interpolation,
        )
        if bundle is None:
            continue

        X_sess: np.ndarray = bundle["X"]   # (T_i, C)
        y_sess: np.ndarray | None = bundle.get("y")

        # ── Window per session to avoid cross-session contamination ───────────
        if windowed:
            X_sess, y_sess = _apply_windowing(
                X_sess, y_sess, window_length, overlap, target_aggregation,
                f"{split_name}/{session_dir.name}",
            )
            if len(X_sess) == 0:
                print(
                    f"[INFO] : Session `{session_dir.name}` produced 0 windows "
                    f"(too short for window_length={window_length}). Skipping."
                )
                continue
            # ── Drop windows containing non-finite values ─────────────────────
            valid = _finite_sample_mask(X_sess)
            if y_sess is not None:
                valid &= _finite_sample_mask(y_sess)
            n_inv = int(np.sum(~valid))
            if n_inv:
                print(
                    f"[INFO] : Dropping {n_inv} window(s) with non-finite values "
                    f"from session `{session_dir.name}` (split `{split_name}`)."
                )
            X_sess = X_sess[valid]
            y_sess = y_sess[valid] if y_sess is not None else None
            if len(X_sess) == 0:
                print(
                    f"[INFO] : Session `{session_dir.name}` has no valid windows "
                    f"after filtering non-finite values. Skipping."
                )
                continue

        all_X.append(X_sess)
        if y_sess is not None:
            all_y.append(y_sess)

    if not all_X:
        return None

    X_combined = np.concatenate(all_X, axis=0)
    y_combined = np.concatenate(all_y, axis=0) if all_y else None

    if require_targets and y_combined is None:
        raise ValueError(
            f"Split `{split_name}` requires a target. "
            "Please set `dataset.target_name` in your configuration file."
        )

    print(
        f"[INFO] : Split `{split_name}` — "
        f"{X_combined.shape[0]} {'windows' if windowed else 'timesteps'} "
        f"across {len(sessions)} session(s)."
    )

    return {
        "X": X_combined,
        "y": y_combined,
        "is_continuous": not windowed,
        "_folder_windowed": windowed,
    }
