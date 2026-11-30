# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Orchestrator for the TSC tsai classification pipeline.

This module is the public entry point.  It dispatches to the dataset loaders
(tsai UCR/UEA archive, NPZ files, CSV files) and exposes
:class:`TsaiClassificationDataset`.

Exported symbols
----------------
* TsaiClassificationDataset
* _load_classification_data
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from omegaconf import DictConfig
import torch

from fastai.data.load import DataLoader as FastaiDataLoader
from torch.utils.data import TensorDataset

from ._common import (
    _apply_fft,
    _apply_standardization,
    _apply_windowing,
    _compute_standardization_params,
    _encode_labels,
    _resolve_classes,
    _sanitize_bundle,
    _stratified_split,
    _to_label_array,
)
from ._csv_loader import _load_single_csv_split
from ._npz_loader import _load_npz_split
from ._ucr_loader import _load_ucr_data, resolve_ucr_dataset_name

_SPLITS = ("train", "valid", "test", "quantization", "predict")
_SPLIT_PATHS = {
    "train": "training_path",
    "valid": "validation_path",
    "test": "test_path",
    "quantization": "quantization_path",
    "predict": "prediction_path",
}
_MAX_CLASSES_PRINTED = 20


def _resolve_batch_size(cfg: DictConfig) -> int:
    """Read batch size from training config or return the default value."""
    if hasattr(cfg, "training") and hasattr(cfg.training, "batch_size") and cfg.training.batch_size:
        return int(cfg.training.batch_size)
    return 64


def _make_loader(X: np.ndarray, y: np.ndarray | None, batch_size: int, include_targets: bool):
    """Build a FastAI DataLoader from raw arrays.

    Args:
        X: Feature array of shape ``(n_samples, n_channels, seq_len)``.
        y: Encoded class ids of shape ``(n_samples,)``, or ``None``.
        batch_size: Batch size for iteration.
        include_targets: When ``True``, pair each sample with its class id.

    Returns:
        FastaiDataLoader: Ready-to-use dataloader (``shuffle=False``).
    """
    x_tensor = torch.as_tensor(X, dtype=torch.float32)
    if include_targets:
        y_tensor = torch.zeros((len(X),), dtype=torch.long) if y is None else torch.as_tensor(y, dtype=torch.long)
        dataset = TensorDataset(x_tensor, y_tensor)
    else:
        dataset = TensorDataset(x_tensor)
    return FastaiDataLoader(dataset, bs=batch_size, shuffle=False, drop_last=False, num_workers=0)


def _load_path_split(cfg: DictConfig, split_name: str, require_targets: bool) -> dict | None:
    """Load a split from ``dataset.<split>_path`` (``.npz`` or ``.csv`` file)."""
    path_value = getattr(cfg.dataset, _SPLIT_PATHS[split_name], None)
    if not path_value:
        return None
    file_path = Path(str(path_value))
    suffix = file_path.suffix.lower()
    if suffix == ".npz":
        return _load_npz_split(file_path, split_name, require_targets)
    if suffix == ".csv":
        return _load_single_csv_split(
            file_path,
            getattr(cfg.dataset, "target", None),
            getattr(cfg.dataset, "reshape_pattern", None),
            getattr(cfg.dataset, "reshape_axes", None),
            split_name,
            require_targets,
        )
    raise ValueError(
        f"Unsupported path type for split `{split_name}`: `{file_path}`. Expected a .npz or a .csv file."
    )


def _print_class_summary(classes: list[str]) -> None:
    shown = classes[:_MAX_CLASSES_PRINTED]
    suffix = ", ..." if len(classes) > _MAX_CLASSES_PRINTED else ""
    print(f"[INFO] : {len(classes)} classes: [{', '.join(shown)}{suffix}]")


def _load_classification_data(cfg: DictConfig) -> dict:
    """Load a classification dataset (UCR/UEA, NPZ or CSV) and build its dataloaders.

    Args:
        cfg: Parsed runtime configuration with ``dataset``, ``preprocessing`` and ``training`` sections.

    Returns:
        dict: Keys ``"X"``, ``"y"``, ``"splits"`` (train + validation arrays used by the trainer),
            ``"classes"`` (ordered class labels; index == class id), ``"train"``, ``"valid"``, ``"test"``,
            ``"quantization"`` and ``"predict"`` (dataloaders yielding ``(x, class_id)``).

    Raises:
        ValueError: If required splits are missing or standardization is requested without training data.
    """
    dataset_id = cfg.dataset.dataset_id
    print(f"[INFO] : Dataset name: {dataset_id}")

    bundles: dict[str, dict | None] = {name: None for name in _SPLITS}
    ucr_name = resolve_ucr_dataset_name(dataset_id) if cfg.dataset.dataset_name == "tsai_ucr" else None
    if ucr_name is not None:
        ucr_data = _load_ucr_data(cfg, ucr_name)
        bundles["train"], bundles["test"] = ucr_data["train"], ucr_data["test"]
    else:
        for name in _SPLITS:
            bundles[name] = _load_path_split(cfg, name, require_targets=name in ("train", "valid", "test"))

    # ── Encode labels with one class list shared by every split ───────────────
    label_arrays = {name: _to_label_array(b["y"]) if b is not None else None for name, b in bundles.items()}
    class_names = getattr(cfg.dataset, "class_names", None)
#    if ucr_name is not None and class_names:
#        # UCR datasets only have numeric labels ("1", "2", ...): give them the names, in sorted label order.
#        raw_labels = _resolve_classes(list(label_arrays.values()))
#        names = [str(c) for c in class_names]
#        if len(names) == len(raw_labels) and not set(raw_labels) <= set(names):
    if class_names and any(arr is not None for arr in label_arrays.values()):
        # Map source labels to explicit class names in sorted label order when they differ.
        raw_labels = _resolve_classes(list(label_arrays.values()))
        names = _resolve_classes([], class_names)
        # Outside UCR, only numeric labels are remapped: remapping arbitrary strings by sorted order could
        # silently attach the wrong names when `class_names` merely differs from the dataset's labels.
        remappable = ucr_name is not None or all(label.lstrip("-").isdigit() for label in raw_labels)
        if remappable and len(names) == len(raw_labels) and not set(raw_labels) <= set(names):
            mapping = dict(zip(raw_labels, names))
            label_arrays = {
                name: np.array([mapping[str(v)] for v in arr], dtype=object) if arr is not None else None
                for name, arr in label_arrays.items()
            }
    classes = _resolve_classes(list(label_arrays.values()), class_names)
    for name, bundle in bundles.items():
        if bundle is not None:
            bundle["y"] = _encode_labels(label_arrays[name], classes, name)
            bundles[name] = _sanitize_bundle(bundle, name)
    _print_class_summary(classes)

    # ── Generate missing validation / test / quantization splits from train ───
    # Done on whole samples, before windowing, so that the windows of one series never straddle two splits.
    train_bundle = bundles["train"]
    if train_bundle is not None:
        rng = np.random.default_rng(int(getattr(cfg.dataset, "seed", 123)))
        train_X, train_y = train_bundle["X"], train_bundle["y"]
        remaining = np.arange(len(train_X))

        def _carve(fraction: float) -> np.ndarray:
            nonlocal remaining
            picked, rest = _stratified_split(train_y[remaining], fraction, rng)
            carved = remaining[picked]
            remaining = remaining[rest]
            return carved

        validation_split = float(getattr(cfg.dataset, "validation_split", 0.0) or 0.0)
        test_split = float(getattr(cfg.dataset, "test_split", 0.0) or 0.0)
        if bundles["valid"] is None and validation_split:
            valid_idx = _carve(validation_split)
            if len(valid_idx):
                bundles["valid"] = {"X": train_X[valid_idx], "y": train_y[valid_idx]}
        if bundles["test"] is None and test_split:
            test_idx = _carve(test_split)
            if len(test_idx):
                bundles["test"] = {"X": train_X[test_idx], "y": train_y[test_idx]}
        if validation_split and bundles["valid"] is None and bundles["test"] is not None:
            print("[WARN] : Training split too small to hold out a validation set; using the test split for validation.")
            bundles["valid"] = bundles["test"]

        bundles["train"] = {"X": train_X[remaining], "y": train_y[remaining]}

        if bundles["quantization"] is None and getattr(cfg.dataset, "quantization_split", None):
            quant_count = int(round(len(remaining) * float(cfg.dataset.quantization_split)))
            if quant_count > 0:
                quant_count = min(max(1, quant_count), len(remaining))
                quant_idx = np.sort(rng.choice(remaining, size=quant_count, replace=False))
                bundles["quantization"] = {"X": train_X[quant_idx], "y": train_y[quant_idx]}

    # ── Windowing: every sample is cut into sub-windows inheriting its class ──
    window_length = getattr(cfg.preprocessing, "window_length", None)
    if window_length is not None:
        window_length = int(window_length)
        overlap = float(getattr(cfg.preprocessing, "overlap", 0.0))
        stride = max(1, round(window_length * (1.0 - overlap)))
        print(f"[INFO] : Applying windowing (window_length={window_length}, overlap={overlap:.2f}, stride={stride}).")
        for name, bundle in bundles.items():
            if bundle is not None:
                X_w, y_w = _apply_windowing(bundle["X"], bundle.get("y"), window_length, overlap, name)
                bundles[name] = {"X": X_w, "y": y_w}
                print(f"[INFO] : After windowing, split `{name}`: {len(X_w)} samples of length {X_w.shape[-1]}.")

    # ── FFT ────────────────────────────────────────────────────────────────────
    apply_fft = bool(getattr(cfg.preprocessing, "apply_fft", False))
    if apply_fft:
        print("[INFO] : Applying FFT preprocessing on time axis.")
        input_shape = getattr(getattr(cfg, "model", None), "input_shape", None)
        seq_len = int(input_shape[-1]) if input_shape else None
        for name, bundle in bundles.items():
            if bundle is not None:
                bundles[name] = {"X": _apply_fft(np.asarray(bundle["X"]), seq_len), "y": bundle["y"]}

    for name, bundle in bundles.items():
        if bundle is not None:
            bundle["X"] = np.asarray(bundle["X"]).astype(np.float32, copy=False)

    # ── Standardization (statistics from the training split only) ─────────────
    if bool(getattr(cfg.preprocessing, "standardization", True)):
        if bundles["train"] is None:
            raise ValueError("Standardization requires training data.")
        domain = "frequency" if apply_fft else "time"
        train_indices = np.arange(len(bundles["train"]["X"]), dtype=np.int64)
        mean_val, std_val = _compute_standardization_params(bundles["train"]["X"], train_indices, domain)
        print(f"[INFO] : Applying dataset-level standardization (domain={domain}).")
        for bundle in bundles.values():
            if bundle is not None:
                bundle["X"] = _apply_standardization(bundle["X"], mean_val, std_val, domain)
    else:
        print("[INFO] : Standardization disabled by configuration.")

    # ── Dataloaders ───────────────────────────────────────────────────────────
    batch_size = _resolve_batch_size(cfg)
    X = y = None
    splits: tuple = tuple()
    if bundles["train"] is not None and bundles["valid"] is not None:
        n_train = len(bundles["train"]["X"])
        n_valid = len(bundles["valid"]["X"])
        X = np.concatenate([bundles["train"]["X"], bundles["valid"]["X"]], axis=0)
        y = np.concatenate([bundles["train"]["y"], bundles["valid"]["y"]], axis=0)
        splits = (
            np.arange(0, n_train, dtype=np.int64),
            np.arange(n_train, n_train + n_valid, dtype=np.int64),
        )

    def _loader(name: str):
        bundle = bundles[name]
        if bundle is None:
            return None
        return _make_loader(bundle["X"], bundle.get("y"), batch_size, include_targets=bundle.get("y") is not None)

    train_dl, valid_dl = _loader("train"), _loader("valid")
    test_dl = _loader("test") if bundles["test"] is not None else valid_dl
    quantization_dl = _loader("quantization")
    predict_dl = _loader("predict") if bundles["predict"] is not None else test_dl

    for name in _SPLITS:
        if bundles[name] is not None:
            print(f"[INFO] : Split `{name}` sample count: {len(bundles[name]['X'])}")

    return {
        "X": X,
        "y": y,
        "splits": splits,
        "classes": classes,
        "train": train_dl,
        "valid": valid_dl,
        "test": test_dl,
        "quantization": quantization_dl,
        "predict": predict_dl,
    }


class TsaiClassificationDataset:
    """Dataset wrapper that loads UCR/UEA, NPZ or CSV classification datasets.

    Attributes:
        cfg: Parsed runtime configuration used to resolve dataset paths and splits.
    """

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg

    def load(self) -> dict:
        """Load the dataset and return dataloaders, raw arrays and the class list."""
        return _load_classification_data(self.cfg)
