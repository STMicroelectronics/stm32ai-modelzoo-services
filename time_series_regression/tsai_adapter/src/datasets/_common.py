# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Shared data types and pure-NumPy utilities for the TSR tsai pipeline.

Exported symbols
----------------
* TsaiRegressionData
* _finite_sample_mask
* _drop_invalid_samples
* _filter_monash_splits
* _sanitize_bundle
* _aggregate_target
* _apply_windowing
* _resample_to_grid_regular_zoh
* _resample_to_grid_regular_linear
* _resample_to_grid
* _apply_fft
* _compute_standardization_params
* _apply_standardization
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class TsaiRegressionData:
    """Container for a fully loaded Monash regression dataset.

    Attributes:
        X: Time-series feature array of shape ``(n_samples, n_channels, seq_len)``.
        y: Target array of shape ``(n_samples,)`` or ``(n_samples, n_targets)``.
        splits: Tuple of index arrays defining the train and validation splits.
        dls: Resolved tsai dataloaders object.
    """

    X: np.ndarray
    y: np.ndarray
    splits: tuple
    dls: object


# ── Sample validation ─────────────────────────────────────────────────────────

def _finite_sample_mask(values: np.ndarray) -> np.ndarray:
    """Return a boolean mask of samples that contain only finite values.

    Args:
        values: Array of shape ``(n_samples, ...)`` to check.

    Returns:
        np.ndarray: 1-D boolean mask of length ``n_samples`` where ``True``
        indicates that all elements in that sample are finite.
    """
    finite_mask = np.isfinite(values)
    if values.ndim == 1:
        return finite_mask
    return np.all(finite_mask.reshape(len(values), -1), axis=1)


def _drop_invalid_samples(
    X: np.ndarray,
    y: np.ndarray,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove samples containing non-finite values from X and y.

    Args:
        X: Feature array of shape ``(n_samples, ...)``.
        y: Target array of shape ``(n_samples, ...)``.
        label: Human-readable split label used in log messages.

    Returns:
        tuple[np.ndarray, np.ndarray]: Filtered ``(X, y)`` without invalid samples.
    """
    valid_mask = _finite_sample_mask(X) & _finite_sample_mask(y)

    dropped_count = int(valid_mask.size - np.count_nonzero(valid_mask))
    if dropped_count:
        print(
            f"[INFO] : Dropping {dropped_count} samples with non-finite values from `{label}`."
        )
    return X[valid_mask], y[valid_mask]


def _filter_monash_splits(
    X: np.ndarray,
    y: np.ndarray,
    splits: tuple,
    dataset_id: str,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Filter invalid samples from each Monash split and remap indices contiguously.

    Args:
        X: Feature array covering all splits.
        y: Target array covering all splits.
        splits: Tuple of index arrays defining each split.
        dataset_id: Dataset identifier used in log messages.

    Returns:
        tuple: Filtered ``(X, y, splits)`` with remapped contiguous indices.
    """
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    remapped_splits: list[np.ndarray] = []
    current_index = 0

    for split_index, split in enumerate(splits):

        split_name = "train" if split_index == 0 else "valid" if split_index == 1 else f"split_{split_index}"
        split_X = X[split]
        split_y = y[split]
        split_X, split_y = _drop_invalid_samples(split_X, split_y, f"{dataset_id}:{split_name}")

        next_index = current_index + len(split_X)
        remapped_splits.append(np.arange(current_index, next_index, dtype=np.int64))
        X_parts.append(split_X)
        y_parts.append(split_y)
        current_index = next_index

    X_filtered = np.concatenate(X_parts, axis=0)
    y_filtered = np.concatenate(y_parts, axis=0)
    return X_filtered, y_filtered, tuple(remapped_splits)


def _sanitize_bundle(
    bundle: dict | None,
    split_name: str,
) -> dict | None:
    """Filter non-finite samples from a data bundle.

    Args:
        bundle: Dictionary with keys ``"X"`` and optionally ``"y"``, or ``None``.
        split_name: Split label used in log messages.

    Returns:
        dict | None: Sanitized bundle, or ``None`` if the input was ``None``.

    Raises:
        ValueError: If all samples are removed after filtering.
    """
    if bundle is None:
        return None

    X = bundle["X"]
    y = bundle.get("y")

    if y is None:
        valid_mask = _finite_sample_mask(X)
        dropped_count = int(valid_mask.size - np.count_nonzero(valid_mask))
        if dropped_count:
            print(
                f"[INFO] : Dropping {dropped_count} samples with non-finite values from `{split_name}`."
            )
        sanitized_X = X[valid_mask]
        if len(sanitized_X) == 0:
            raise ValueError(f"All samples were removed from split `{split_name}` after filtering invalid features.")
        return {"X": sanitized_X, "y": None}

    sanitized_X, sanitized_y = _drop_invalid_samples(X, y, split_name)
    if len(sanitized_X) == 0:
        raise ValueError(f"All samples were removed from split `{split_name}` after filtering invalid values.")

    return {"X": sanitized_X, "y": sanitized_y}


# ── Windowing helpers ──────────────────────────────────────────────────────────

def _aggregate_target(y_slice: np.ndarray, method: str | None) -> float | np.ndarray:
    """Reduce a target time slice to a scalar or a target vector.

    Handles both single-target (``y_slice`` shape ``(W,)``) and multi-target
    (``y_slice`` shape ``(W, n_targets)``) inputs.  For multi-target the
    reduction is applied independently per column and the result is a 1-D
    array of shape ``(n_targets,)``.

    Args:
        y_slice: Target values for one window — shape ``(W,)`` or
            ``(W, n_targets)``.
        method: One of ``"mean"`` (default), ``"min"``, ``"max"``, or
            ``"last"`` (value at the final timestep of the window, e.g. for
            online thermal estimation).

    Returns:
        float | np.ndarray: Scalar for single-target; ``(n_targets,)`` array
            for multi-target.

    Raises:
        ValueError: If ``method`` is not in the supported set.
    """
    is_multi = y_slice.ndim == 2  # (W, n_targets)
    axis = 0 if is_multi else None
    if method is None or method == "mean":
        result = np.mean(y_slice, axis=axis)
    elif method == "min":
        result = np.min(y_slice, axis=axis)
    elif method == "max":
        result = np.max(y_slice, axis=axis)
    elif method == "last":
        result = y_slice[-1]  # scalar or (n_targets,) — no reduction needed
    else:
        raise ValueError(
            f"Unknown target_aggregation `{method}`. Supported: mean, min, max, last."
        )
    return result.astype(np.float32) if is_multi else float(result)


def _apply_windowing(
    X: np.ndarray,
    y: np.ndarray | None,
    window_length: int,
    overlap: float,
    target_aggregation: str | None,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Slide a fixed-size window over time series data to produce fixed-length samples.

    Handles two input shapes:

    * **Continuous** ``(T, C)`` — raw time series loaded from CSV files.
      Windows are formed along the time axis.  ``y`` must be ``None`` or
      shape ``(T,)`` (a target time series aligned with the feature rows).

    * **Pre-windowed** ``(N, C, L)`` — existing per-sample arrays each of
      length ``L``.  When ``window_length < L`` each sample is split into
      sub-windows; when ``window_length >= L`` the array is returned unchanged.

    Incomplete final windows are **dropped** (no padding).

    Args:
        X: Feature array of shape ``(T, C)`` or ``(N, C, L)``.
        y: Target array of shape ``(T,)`` / ``(N,)`` / ``(N, L)`` or ``None``.
        window_length: Number of time steps per output window.
        overlap: Fraction of each window shared with the next one,
            in the range ``[0.0, 1.0)``.
            ``0.0`` → stride = ``window_length`` (no overlap);
            ``0.5`` → 50 % overlap (stride = ``window_length // 2``);
            values close to ``1.0`` → stride approaches 1 (maximum overlap).
            Stride is computed as ``max(1, round(window_length * (1 - overlap)))``.
        target_aggregation: Reduction method for target slices
            (``"mean"``, ``"min"``, or ``"max"``).  Applied when the target
            is a time series aligned with the window.
        split_name: Label used in log messages.

    Returns:
        tuple[np.ndarray, np.ndarray | None]:
            ``(X_windows, y_windows)`` of shapes
            ``(N_out, C, window_length)`` and ``(N_out,)`` (or ``None``).

    Notes:
        When ``window_length`` exceeds the original sequence length a message is
        printed and the data are returned unchanged.  Incomplete tail windows
        (timesteps that do not fill a full window) are silently dropped; a
        message is printed with the number of dropped timesteps.
    """
    stride = max(1, round(window_length * (1.0 - overlap)))

    # ── Continuous input: (T, C) ───────────────────────────────────────────────
    if X.ndim == 2:
        T, C = X.shape
        if window_length > T:
            print(
                f"[INFO] : window_length ({window_length}) is greater than the "
                f"original frame length ({T}) for split `{split_name}`. "
                "The data will be used as-is without windowing."
            )
            X_single = X[np.newaxis].transpose(0, 2, 1)  # (1, C, T)
            y_single = y[np.newaxis] if y is not None else None
            return X_single, y_single

        starts = range(0, T - window_length + 1, stride)
        tail = T - (starts[-1] + window_length) if len(starts) else T
        if tail > 0:
            print(
                f"[INFO] : Dropping {tail} incomplete tail timestep(s) from split "
                f"`{split_name}` (last window would need {window_length} steps, "
                f"{tail} remain)."
            )
        X_out = np.stack(
            [X[s:s + window_length, :].T for s in starts], axis=0
        )  # (N, C, W)
        y_out: np.ndarray | None = None
        if y is not None:
            y_out = np.array(
                [_aggregate_target(y[s:s + window_length], target_aggregation) for s in starts],
                dtype=np.float32,
            )
        return X_out, y_out

    # ── Pre-windowed input: (N, C, L) ──────────────────────────────────────────
    if X.ndim == 3:
        N, C, L = X.shape
        if window_length >= L:
            print(
                f"[INFO] : window_length ({window_length}) is greater than or equal to the "
                f"original sequence length ({L}) for split `{split_name}`. "
                "The data will be used as-is without windowing."
            )
            return X, y


        # Determine whether y contains per-timestep values or per-sample scalars
        y_is_timeseries = y is not None and y.ndim == 2 and y.shape[1] == L

        starts = list(range(0, L - window_length + 1, stride))
        tail = L - (starts[-1] + window_length) if starts else L
        if tail > 0:
            print(
                f"[INFO] : Dropping {tail} incomplete tail timestep(s) per sample "
                f"from split `{split_name}` (last window would need {window_length} "
                f"steps, {tail} remain)."
            )

        X_windows: list[np.ndarray] = []
        y_windows: list = []

        for i in range(N):
            xi = X[i]  # (C, L)
            for s in starts:
                X_windows.append(xi[:, s:s + window_length])
                if y is not None:
                    if y_is_timeseries:
                        y_windows.append(
                            _aggregate_target(y[i, s:s + window_length], target_aggregation)
                        )
                    else:
                        # Scalar or multi-target — replicate unchanged for every sub-window
                        y_windows.append(y[i])

        if not X_windows:
            return X[:0], (y[:0] if y is not None else None)

        X_out = np.stack(X_windows, axis=0)  # (N_new, C, W)
        y_out = np.array(y_windows, dtype=np.float32) if y is not None else None
        return X_out, y_out

    raise ValueError(
        f"[split `{split_name}`] Unexpected X shape for windowing: {X.shape}. "
        "Expected (T, C) for continuous data or (N, C, L) for pre-windowed data."
    )


# ── Resampling helpers ─────────────────────────────────────────────────────────

def _resample_to_grid_regular_zoh(
    t_ref: np.ndarray,
    t_src: np.ndarray,
    data_src: np.ndarray,
) -> np.ndarray:
    """ZOH resampling optimised for a **uniformly-sampled** source grid.

    Uses arithmetic floor-division instead of binary search, giving O(N)
    index computation versus O(N log M) for :func:`np.searchsorted`.

    Args:
        t_ref: Target timestamps, shape ``(T_ref,)``.
        t_src: Source timestamps, shape ``(T_src,)``.  Must be uniformly spaced
            and sorted ascending.
        data_src: Source data, shape ``(T_src,)`` or ``(T_src, C)``.

    Returns:
        ndarray (float32): Resampled data, shape ``(T_ref,)`` or ``(T_ref, C)``.
    """
    squeeze = data_src.ndim == 1
    if squeeze:
        data_src = data_src[:, None]

    dt = t_src[1] - t_src[0]
    idx = np.floor((t_ref - t_src[0]) / dt).astype(np.int64)
    idx = np.clip(idx, 0, len(t_src) - 1)

    out = data_src[idx].astype(np.float32)
    return out[:, 0] if squeeze else out


def _resample_to_grid_regular_linear(
    t_ref: np.ndarray,
    t_src: np.ndarray,
    data_src: np.ndarray,
) -> np.ndarray:
    """Linear resampling optimised for a **uniformly-sampled** source grid.

    Vectorises the lerp across all channels simultaneously using arithmetic
    index computation instead of a per-channel :func:`np.interp` call.
    Boundary behaviour matches :func:`np.interp` (constant extrapolation).

    Args:
        t_ref: Target timestamps, shape ``(T_ref,)``.
        t_src: Source timestamps, shape ``(T_src,)``.  Must be uniformly spaced
            and sorted ascending.
        data_src: Source data, shape ``(T_src,)`` or ``(T_src, C)``.

    Returns:
        ndarray (float32): Resampled data, shape ``(T_ref,)`` or ``(T_ref, C)``.
    """
    squeeze = data_src.ndim == 1
    if squeeze:
        data_src = data_src[:, None]

    dt = t_src[1] - t_src[0]
    x = (t_ref - t_src[0]) / dt

    i0 = np.floor(x).astype(np.int64)
    i0 = np.clip(i0, 0, len(t_src) - 2)
    i1 = i0 + 1

    alpha = (x - i0).astype(np.float32)
    out = (1.0 - alpha)[:, None] * data_src[i0] + alpha[:, None] * data_src[i1]

    # Constant extrapolation at boundaries (matches np.interp)
    out[t_ref <= t_src[0]] = data_src[0]
    out[t_ref >= t_src[-1]] = data_src[-1]

    return (out.astype(np.float32)[:, 0]) if squeeze else out.astype(np.float32)


def _resample_to_grid(
    t_ref: np.ndarray,
    t_src: np.ndarray,
    data_src: np.ndarray,
    method: str,
) -> np.ndarray:
    """Resample *data_src* from *t_src* onto a target time grid *t_ref*.

    Automatically detects whether *t_src* is uniformly sampled and dispatches
    to the O(N) arithmetic fast-path (:func:`_resample_to_grid_regular_zoh` /
    :func:`_resample_to_grid_regular_linear`) when possible, falling back to
    binary-search / per-channel :func:`np.interp` for irregular grids.

    Args:
        t_ref: Target time stamps, shape ``(T_ref,)``.
        t_src: Source time stamps, shape ``(T_src,)``. Must be sorted ascending.
        data_src: Source data, shape ``(T_src,)`` or ``(T_src, C)``.
        method: ``"linear"`` or ``"zero_order_hold"``.

    Returns:
        ndarray: Resampled data, shape ``(T_ref,)`` or ``(T_ref, C)``.

    Raises:
        ValueError: If *method* is not supported.
    """
    # Detect uniform sampling (relative tolerance 1e-4 of one interval)
    t64 = t_src.astype(np.float64)
    diffs = np.diff(t64)
    dt = float(diffs[0]) if len(diffs) else 1.0
    is_regular = bool(dt > 0 and np.all(np.abs(diffs - dt) < 1e-4 * dt))

    if method == "linear":
        if is_regular:
            return _resample_to_grid_regular_linear(t_ref, t_src, data_src)
        # Irregular fallback: per-channel np.interp
        squeeze = data_src.ndim == 1
        if squeeze:
            data_src = data_src[:, np.newaxis]
        C = data_src.shape[1]
        out = np.empty((len(t_ref), C), dtype=np.float32)
        for c in range(C):
            out[:, c] = np.interp(t_ref, t64, data_src[:, c].astype(np.float64))
        return out[:, 0] if squeeze else out

    if method == "zero_order_hold":
        if is_regular:
            return _resample_to_grid_regular_zoh(t_ref, t_src, data_src)
        # Irregular fallback: binary search
        squeeze = data_src.ndim == 1
        if squeeze:
            data_src = data_src[:, np.newaxis]
        idx = np.searchsorted(t64, t_ref.astype(np.float64), side="right") - 1
        idx = np.clip(idx, 0, len(t_src) - 1)
        out = data_src[idx].astype(np.float32)
        return out[:, 0] if squeeze else out

    raise ValueError(
        f"Unknown `preprocessing.resampling_interpolation` value: `{method}`. "
        "Supported values: 'linear', 'zero_order_hold'."
    )


# ── FFT helper ─────────────────────────────────────────────────────────────────

def _apply_fft(X: np.ndarray, seq_len: int | None) -> np.ndarray:
    """Convert a time-domain window to its FFT magnitude spectrum.

    `rfft` is computed along the last axis and only the first `seq_len` bins
    are kept (the trailing bins, including the Nyquist bin, are dropped), so
    `model.input_shape`'s last dimension is directly the desired number of
    output bins instead of a value the user has to derive by hand.

    Args:
        X: Time-domain array; FFT is computed along the last axis.
        seq_len: Number of frequency bins to keep, or `None` to keep the full
            `rfft` output (used when `model.input_shape` isn't known yet,
            e.g. during training with an auto-inferred input shape).

    Returns:
        np.ndarray: FFT magnitude spectrum, float32.

    Raises:
        ValueError: If `seq_len` exceeds the number of bins produced by
            `rfft` — the raw window is too short for the requested output.
    """
    X = np.abs(np.fft.rfft(X, axis=-1)).astype(np.float32, copy=False)
    if seq_len is not None:
        if seq_len > X.shape[-1]:
            raise ValueError(
                f"`model.input_shape`'s last dimension ({seq_len}) exceeds the "
                f"{X.shape[-1]} frequency bins produced by the FFT. Increase "
                f"`preprocessing.window_length` so that window_length // 2 + 1 >= {seq_len}."
            )
        X = X[..., :seq_len]
    return X


# ── Standardization helpers ────────────────────────────────────────────────────

def _compute_standardization_params(
    X: np.ndarray,
    train_indices: np.ndarray,
    domain: str,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Compute train-split statistics for dataset-level standardization."""
    X_train = X[train_indices]

    if domain == "time":
        mean_vec = np.mean(X_train, axis=(0, 2), dtype=np.float64)
        std_vec = np.sqrt(np.var(X_train, axis=(0, 2), dtype=np.float64) + 1e-8)
        return mean_vec, std_vec

    mean_vec = np.mean(X_train, axis=0, dtype=np.float64)
    std_vec = np.sqrt(np.var(X_train, axis=0, dtype=np.float64) + 1e-8)
    return mean_vec, std_vec


def _apply_standardization(
    X: np.ndarray,
    mean_val: float | np.ndarray,
    std_val: float | np.ndarray,
    domain: str,
) -> np.ndarray:
    """Apply dataset-level standardization to full X using precomputed stats."""
    if domain == "time":
        mean_vec = np.asarray(mean_val, dtype=np.float64).reshape(1, -1, 1)
        std_vec = np.asarray(std_val, dtype=np.float64).reshape(1, -1, 1)
        standardized = (X - mean_vec) / std_vec
    else:
        mean_vec = np.asarray(mean_val, dtype=np.float64)[np.newaxis, ...]
        std_vec = np.asarray(std_val, dtype=np.float64)[np.newaxis, ...]
        standardized = (X - mean_vec) / std_vec
    return standardized.astype(np.float32, copy=False)
