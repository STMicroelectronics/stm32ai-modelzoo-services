# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Shared data types and pure-NumPy utilities for the TSC tsai pipeline.

Exported symbols
----------------
* _finite_sample_mask
* _drop_invalid_samples
* _sanitize_bundle
* _normalize_label
* _label_sort_key
* _to_label_array
* _resolve_classes
* _encode_labels
* _stratified_split
* _apply_windowing
* _apply_fft
* _compute_standardization_params
* _apply_standardization
"""

from __future__ import annotations

import numpy as np


# ── Sample validation ─────────────────────────────────────────────────────────

def _finite_sample_mask(values: np.ndarray) -> np.ndarray:
    """Return a boolean mask of samples that contain only finite values.

    Args:
        values: Array of shape ``(n_samples, ...)`` to check.

    Returns:
        np.ndarray: 1-D boolean mask of length ``n_samples``.
    """
    finite_mask = np.isfinite(values)
    if values.ndim == 1:
        return finite_mask
    return np.all(finite_mask.reshape(len(values), -1), axis=1)


def _drop_invalid_samples(
    X: np.ndarray,
    y: np.ndarray | None,
    label: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Remove samples whose features contain non-finite values.

    Labels are not checked here: they are encoded as integers beforehand, so
    they are always finite.

    Args:
        X: Feature array of shape ``(n_samples, ...)``.
        y: Encoded label array of shape ``(n_samples,)`` or ``None``.
        label: Human-readable split label used in log messages.

    Returns:
        tuple: Filtered ``(X, y)``.
    """
    valid_mask = _finite_sample_mask(X)
    dropped_count = int(valid_mask.size - np.count_nonzero(valid_mask))
    if dropped_count:
        print(f"[INFO] : Dropping {dropped_count} samples with non-finite values from `{label}`.")
    return X[valid_mask], (y[valid_mask] if y is not None else None)


def _sanitize_bundle(bundle: dict | None, split_name: str) -> dict | None:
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
    X, y = _drop_invalid_samples(bundle["X"], bundle.get("y"), split_name)
    if len(X) == 0:
        raise ValueError(f"All samples were removed from split `{split_name}` after filtering invalid features.")
    return {"X": X, "y": y}


# ── Label helpers ─────────────────────────────────────────────────────────────

def _normalize_label(value) -> str:
    """Convert a raw label (str, bytes, int, float, numpy scalar) to a canonical string.

    Integral floats are rendered without a decimal part (``1.0`` -> ``"1"``) so
    that ``1``, ``1.0`` and ``"1"`` all denote the same class.
    """
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text


def _label_sort_key(labels: list[str]):
    """Return a sort key: numeric order when every label is numeric, else lexicographic."""
    try:
        for label in labels:
            float(label)
        return lambda label: float(label)
    except ValueError:
        return lambda label: label


def _to_label_array(y: np.ndarray | None) -> np.ndarray | None:
    """Reshape raw labels to a 1-D array of canonical string labels.

    Accepts ``(n,)``, ``(n, 1)`` and one-hot ``(n, k)`` (``k > 1``) arrays.

    Args:
        y: Raw label array or ``None``.

    Returns:
        np.ndarray | None: 1-D object array of canonical string labels.
    """
    if y is None:
        return None
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    elif y.ndim == 2 and y.shape[1] > 1:
        y = np.argmax(y, axis=1)
    elif y.ndim != 1:
        raise ValueError(
            f"Class labels must have shape (n,), (n, 1) or one-hot (n, k). Received shape {y.shape}."
        )
    return np.array([_normalize_label(v) for v in y], dtype=object)


def _resolve_classes(label_arrays: list[np.ndarray | None], class_names: list | None = None) -> list[str]:
    """Build the ordered class list used to encode labels as integers.

    Args:
        label_arrays: Canonical label arrays of every available split (``None`` entries are ignored).
        class_names: Optional explicit class order (``dataset.class_names``).

    Returns:
        list[str]: Class labels; the index of a label is its integer class id.

    Raises:
        ValueError: If no labels are available and no ``class_names`` are given.
    """
    if class_names:
        classes = [_normalize_label(c) for c in class_names]
        if len(set(classes)) != len(classes):
            raise ValueError(f"`dataset.class_names` contains duplicate entries: {class_names}")
        return classes

    labels = sorted({str(v) for arr in label_arrays if arr is not None for v in arr})
    if not labels:
        raise ValueError(
            "Unable to determine the class list: no labelled split is available. "
            "Provide a labelled split or set `dataset.class_names`."
        )
    return sorted(labels, key=_label_sort_key(labels))


def _encode_labels(y: np.ndarray | None, classes: list[str], split_name: str) -> np.ndarray | None:
    """Encode canonical string labels as ``int64`` class ids.

    Raises:
        ValueError: If a label is not part of ``classes``.
    """
    if y is None:
        return None
    index = {label: i for i, label in enumerate(classes)}
    unknown = sorted({str(v) for v in y if str(v) not in index})
    if unknown:
        raise ValueError(
            f"Split `{split_name}` contains label(s) {unknown[:10]} that are not in the class list {classes}. "
            "Check `dataset.class_names` and the labels of your dataset files."
        )
    return np.array([index[str(v)] for v in y], dtype=np.int64)


def _stratified_split(
    y: np.ndarray,
    fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Split sample indices into ``(selected, remaining)`` while keeping class proportions.

    For every class with at least two samples, ``round(n_c * fraction)`` samples
    (clamped to ``[1, n_c - 1]``) are selected, so that no class is fully removed
    from the remaining set. Classes with a single sample stay in the remaining set.

    Args:
        y: Encoded labels, shape ``(n,)``.
        fraction: Fraction of every class to select, in ``(0, 1)``.
        rng: NumPy random generator.

    Returns:
        tuple[np.ndarray, np.ndarray]: Sorted selected indices and sorted remaining indices.
    """
    selected: list[np.ndarray] = []
    for class_id in np.unique(y):
        members = rng.permutation(np.flatnonzero(y == class_id))
        if len(members) < 2:
            continue
        count = min(max(1, int(round(len(members) * fraction))), len(members) - 1)
        selected.append(members[:count])
    selected_idx = np.sort(np.concatenate(selected)) if selected else np.empty(0, dtype=np.int64)
    remaining_idx = np.setdiff1d(np.arange(len(y)), selected_idx)
    return selected_idx.astype(np.int64), remaining_idx.astype(np.int64)


# ── Windowing helper ───────────────────────────────────────────────────────────

def _apply_windowing(
    X: np.ndarray,
    y: np.ndarray | None,
    window_length: int,
    overlap: float,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Cut every sample into fixed-length sub-windows that inherit the sample's class.

    Args:
        X: Feature array of shape ``(N, C, L)``.
        y: Encoded labels of shape ``(N,)`` or ``None``.
        window_length: Number of time steps per output window.
        overlap: Fraction of each window shared with the next one, in ``[0.0, 1.0)``.
            Stride is ``max(1, round(window_length * (1 - overlap)))``.
        split_name: Label used in log messages.

    Returns:
        tuple: ``(X_windows, y_windows)`` of shapes ``(N_out, C, window_length)`` and ``(N_out,)``.
            Incomplete tail windows are dropped. When ``window_length >= L`` the data are returned unchanged.

    Raises:
        ValueError: If ``X`` is not 3-D.
    """
    if X.ndim != 3:
        raise ValueError(
            f"[split `{split_name}`] Unexpected X shape for windowing: {X.shape}. Expected (N, C, L)."
        )
    stride = max(1, round(window_length * (1.0 - overlap)))
    n_samples, _, length = X.shape
    if window_length >= length:
        print(
            f"[INFO] : window_length ({window_length}) is greater than or equal to the sequence length "
            f"({length}) for split `{split_name}`. The data will be used as-is without windowing."
        )
        return X, y

    starts = list(range(0, length - window_length + 1, stride))
    tail = length - (starts[-1] + window_length)
    if tail > 0:
        print(
            f"[INFO] : Dropping {tail} incomplete tail timestep(s) per sample from split `{split_name}` "
            f"(last window would need {window_length} steps, {tail} remain)."
        )
    X_out = np.stack([X[:, :, s:s + window_length] for s in starts], axis=1)  # (N, n_win, C, W)
    X_out = X_out.reshape(n_samples * len(starts), X.shape[1], window_length)
    y_out = np.repeat(y, len(starts)) if y is not None else None
    return X_out, y_out


# ── FFT helper ─────────────────────────────────────────────────────────────────

def _apply_fft(X: np.ndarray, seq_len: int | None) -> np.ndarray:
    """Convert time-domain windows to their FFT magnitude spectrum.

    `rfft` is computed along the last axis and only the first `seq_len` bins
    are kept, so `model.input_shape`'s last dimension is directly the number
    of output bins.

    Args:
        X: Time-domain array; FFT is computed along the last axis.
        seq_len: Number of frequency bins to keep, or `None` to keep the full `rfft` output.

    Returns:
        np.ndarray: FFT magnitude spectrum, float32.

    Raises:
        ValueError: If `seq_len` exceeds the number of bins produced by `rfft`.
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
