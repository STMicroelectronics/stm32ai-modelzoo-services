# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Orchestrator for the TSR tsai regression pipeline.

This module is the public entry point.  It dispatches to format-specific
loaders and exposes :class:`TsaiRegressionDataset` which is the only symbol
consumed by the rest of the pipeline.

Exported symbols
----------------
* TsaiRegressionDataset
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from omegaconf import DictConfig, ListConfig
import torch

from fastai.data.load import DataLoader as FastaiDataLoader
from torch.utils.data import TensorDataset
from tsai.basics import get_ts_dls
from tsai.data import external as tsai_external

from ._common import (
    _sanitize_bundle,
    _apply_windowing,
    _apply_fft,
    _compute_standardization_params,
    _apply_standardization,
)
from ._monash_loader import (
    _resolve_batch_size,
    _prepare_monash_regression_data,
    _build_monash_quantization_dl,
)
from ._npz_loader import _load_npz_split
from ._csv_loader import _load_single_csv_split
from ._datasetfactory_loader import _load_folder_split



def _load_non_monash_regression_data(cfg: DictConfig) -> dict:
    """Load external regression datasets from explicit paths and generated splits.

    Args:
        cfg: Parsed runtime configuration with ``dataset.*_path`` attributes and
            optional ``preprocessing`` and ``training`` settings.

    Returns:
        dict: Dataloader dictionary with keys ``"X"``, ``"y"``, ``"splits"``,
            ``"train"``, ``"valid"``, ``"test"``, ``"quantization"``, and ``"predict"``.

    Raises:
        ValueError: If required splits are missing or standardization is requested
            without training data.
    """

    # Config values captured by the _load_split / _load_folder_split closures
    _prep = cfg.preprocessing if hasattr(cfg, "preprocessing") else None
    resampling_interp: str | None = getattr(_prep, "resampling_interpolation", None) if _prep else None
    _wl = getattr(_prep, "window_length", None) if _prep else None
    _window_length_val: int | None = int(_wl) if _wl else None
    _overlap_val: float = float(getattr(_prep, "overlap", 0.0)) if _prep else 0.0
    _target_agg_val: str | None = getattr(_prep, "target_aggregation", None) if _prep else None

    _raw_sensors = getattr(cfg.dataset, "sensors_to_use", None)
    sensors_to_use: list[str] = [str(s) for s in _raw_sensors] if _raw_sensors else []
    # target_name may be a string (single target) or list[str] (multi-target);
    # already validated and typed by parse_config.py.
    target_name_val: str | list[str] | None = getattr(cfg.dataset, "target_name", None)
    # Unified column selector for the single-file CSV loader only (name(s) or position(s)).
    csv_target_val = getattr(cfg.dataset, "target", None)
    csv_layout_val: str = getattr(cfg.dataset, "csv_layout", "long")
    csv_reshape_pattern_val: str | None = getattr(cfg.dataset, "reshape_pattern", None)
    csv_reshape_axes_val: dict | None = getattr(cfg.dataset, "reshape_axes", None)

    def _load_split(
        path_value,
        split_name: str,
        require_targets: bool,
        has_target: bool = False,
    ) -> dict | None:
        """Load a single split from disk — NPZ file or DatasetFactory folder.

        Args:
            path_value:  Directory path (DatasetFactory folder), ``.npz`` file path, or ``None``.
            split_name: Human-readable split name used in error messages.
            require_targets: When ``True``, raise if no target array is found.
            has_target: When ``True``, the dataset is expected to have a target file.

        Returns:
            dict | None: ``{"X": array, "y": array | None}`` for NPZ, or
                ``{"X": array, "y": array | None, "is_continuous": True}`` for folder mode.
                Returns ``None`` when ``path_value`` is empty or ``None``.

        Raises:
            ValueError: For unsupported path types or missing targets.
        """
        if not path_value:
            return None

        file_path = Path(str(path_value))
        suffix = file_path.suffix.lower()

        # ── Folder mode: session sub-directories ──────────────────────────────
        if file_path.is_dir():
            if not sensors_to_use:
                raise ValueError(
                    f"Split `{split_name}` path `{file_path}` is a directory. "
                    "In folder mode, please set `dataset.sensors_to_use` to specify "
                    "which CSV files to load from each session sub-directory."
                )
            effective_target = target_name_val if has_target else None
            return _load_folder_split(
                str(file_path),
                sensors_to_use,
                effective_target,
                split_name,
                require_targets,
                resampling_interpolation=resampling_interp,
                window_length=_window_length_val,
                overlap=_overlap_val,
                target_aggregation=_target_agg_val,
            )

        # ── NPZ mode ───────────────────────────────────────────────────────────
        if suffix == ".npz":
            return _load_npz_split(file_path, split_name, require_targets)

        # ── Single-file CSV mode ────────────────────────────────────────────────
        if suffix == ".csv":
            return _load_single_csv_split(
                file_path, csv_layout_val, csv_target_val, sensors_to_use,
                csv_reshape_pattern_val, csv_reshape_axes_val, split_name, require_targets,
            )

        raise ValueError(
            f"Unsupported path type for split `{split_name}`. "
            "Expected a directory (DatasetFactory folder: multi-session or single-session), "
            "an .npz file, or a single .csv file."
        )

    def _make_loader(X: np.ndarray, y: np.ndarray | None, batch_size: int, include_targets: bool):
        """Build a FastAI DataLoader from raw arrays.

        Args:
            X: Feature array of shape ``(n_samples, n_channels, seq_len)``.
            y: Target array, or ``None`` if no targets are available.
            batch_size: Batch size for iteration.
            include_targets: When ``True``, pair each sample with its target.

        Returns:
            FastaiDataLoader: Ready-to-use dataloader.
        """
        x_tensor = torch.as_tensor(X, dtype=torch.float32)
        if include_targets:
            if y is None:
                y_tensor = torch.zeros((len(X),), dtype=torch.float32)
            else:
                y_tensor = torch.as_tensor(y, dtype=torch.float32)
            dataset = TensorDataset(x_tensor, y_tensor)
        else:
            dataset = TensorDataset(x_tensor)
        return FastaiDataLoader(dataset, bs=batch_size, shuffle=False, drop_last=False, num_workers=0)

    print(f"[INFO] : Dataset name: {cfg.dataset.dataset_id}")

    has_target = target_name_val is not None

    bundles = {
        "train":        _load_split(getattr(cfg.dataset, "training_path",     None), "train",        require_targets=True,  has_target=has_target),
        "valid":        _load_split(getattr(cfg.dataset, "validation_path",   None), "valid",        require_targets=True,  has_target=has_target),
        "test":         _load_split(getattr(cfg.dataset, "test_path",         None), "test",         require_targets=True,  has_target=has_target),
        "quantization": _load_split(getattr(cfg.dataset, "quantization_path", None), "quantization", require_targets=False, has_target=has_target),
        "predict":      _load_split(getattr(cfg.dataset, "prediction_path",   None), "predict",      require_targets=False, has_target=has_target),
    }

    # ── Sanitize pre-windowed (NPZ) bundles; CSV bundles already cleaned ───────
    for key in list(bundles.keys()):
        b = bundles[key]
        if b is not None and not b.get("is_continuous", False):
            bundles[key] = _sanitize_bundle(b, key)

    # ── Apply windowing BEFORE auto-split generation ───────────────────────────
    window_length = getattr(cfg.preprocessing, "window_length", None)
    if window_length is not None:
        window_length = int(window_length)
        overlap           = float(getattr(cfg.preprocessing, "overlap", 0.0))
        target_aggregation = getattr(cfg.preprocessing, "target_aggregation", None)
        stride = max(1, round(window_length * (1.0 - overlap)))
        print(
            f"[INFO] : Applying windowing (window_length={window_length}, "
            f"overlap={overlap:.2f}, stride={stride}, target_aggregation={target_aggregation})."
        )
        for key in list(bundles.keys()):
            b = bundles[key]
            if b is not None and not b.get("_folder_windowed", False):
                X_w, y_w = _apply_windowing(
                    b["X"], b.get("y"),
                    window_length, overlap, target_aggregation, key,
                )
                bundles[key] = {"X": X_w, "y": y_w}
                print(
                    f"[INFO] : After windowing, split `{key}`: "
                    f"{len(X_w)} samples of length {window_length}."
                )

    train_bundle = bundles.get("train")
    if train_bundle is not None:
        rng = np.random.default_rng(int(getattr(cfg.dataset, "seed", 123)))
        train_X = np.asarray(train_bundle["X"])
        train_y = np.asarray(train_bundle["y"])
        needs_generated_validation = bundles["valid"] is None and bool(getattr(cfg.dataset, "validation_split", 0.0))
        needs_generated_test = bundles["test"] is None and bool(getattr(cfg.dataset, "test_split", 0.0))
        if len(train_X) < 2 and (needs_generated_validation or needs_generated_test):
            raise ValueError("At least 2 training samples are required to generate missing validation or test splits.")
        remaining_indices = rng.permutation(len(train_X))

        if needs_generated_validation:
            valid_count = int(round(len(remaining_indices) * float(getattr(cfg.dataset, "validation_split", 0.2))))
            if valid_count > 0 and len(remaining_indices) > 1:
                valid_count = min(max(1, valid_count), len(remaining_indices) - 1)
                valid_indices = remaining_indices[:valid_count]
                remaining_indices = remaining_indices[valid_count:]
                bundles["valid"] = {"X": train_X[valid_indices], "y": train_y[valid_indices]}

        if needs_generated_test:
            test_count = int(round(len(remaining_indices) * float(getattr(cfg.dataset, "test_split", 0.2))))
            if test_count > 0 and len(remaining_indices) > 1:
                test_count = min(max(1, test_count), len(remaining_indices) - 1)
                test_indices = remaining_indices[:test_count]
                remaining_indices = remaining_indices[test_count:]
                bundles["test"] = {"X": train_X[test_indices], "y": train_y[test_indices]}

        bundles["train"] = {"X": train_X[remaining_indices], "y": train_y[remaining_indices]}

        if bundles["quantization"] is None and getattr(cfg.dataset, "quantization_split", None):
            quant_count = int(round(len(remaining_indices) * float(cfg.dataset.quantization_split)))
            if quant_count > 0:
                quant_count = min(max(1, quant_count), len(remaining_indices))
                quant_indices = rng.choice(remaining_indices, size=quant_count, replace=False)
                bundles["quantization"] = {"X": train_X[quant_indices], "y": train_y[quant_indices]}

    if bool(getattr(cfg.preprocessing, "apply_fft", False)):
        print("[INFO] : Applying FFT preprocessing on time axis.")
        input_shape = getattr(getattr(cfg, "model", None), "input_shape", None)
        seq_len = int(input_shape[-1]) if input_shape else None
        for bundle in bundles.values():
            if bundle is not None:
                bundle["X"] = _apply_fft(np.asarray(bundle["X"]), seq_len)

    for bundle in bundles.values():
        if bundle is not None:
            bundle["X"] = np.asarray(bundle["X"]).astype(np.float32, copy=False)
            if bundle.get("y") is not None:
                bundle["y"] = np.asarray(bundle["y"]).astype(np.float32, copy=False)

    train_bundle = bundles.get("train")
    if bool(getattr(cfg.preprocessing, "standardization", True)):
        if train_bundle is None:
            raise ValueError("Standardization requires training data.")
        domain = "frequency" if bool(getattr(cfg.preprocessing, "apply_fft", False)) else "time"
        train_indices = np.arange(len(train_bundle["X"]), dtype=np.int64)
        mean_val, std_val = _compute_standardization_params(train_bundle["X"], train_indices, domain)
        print(f"[INFO] : Applying dataset-level standardization (domain={domain}).")
        for bundle in bundles.values():
            if bundle is not None:
                bundle["X"] = _apply_standardization(bundle["X"], mean_val, std_val, domain)
    else:
        print("[INFO] : Standardization disabled by configuration.")

    batch_size = _resolve_batch_size(cfg)
    train_dl = None
    valid_dl = None
    X = None
    y = None
    splits = tuple()

    if bundles.get("train") is not None and bundles.get("valid") is not None:
        X_train = bundles["train"]["X"]
        y_train = bundles["train"]["y"]
        X_valid = bundles["valid"]["X"]
        y_valid = bundles["valid"]["y"]
        X = np.concatenate([X_train, X_valid], axis=0)
        y = np.concatenate([y_train, y_valid], axis=0)
        splits = (
            np.arange(0, len(X_train), dtype=np.int64),
            np.arange(len(X_train), len(X_train) + len(X_valid), dtype=np.int64),
        )
        dls = get_ts_dls(X, y, splits=splits, bs=batch_size, drop_last=False)
        train_dl = getattr(dls, "train", None)
        valid_dl = getattr(dls, "valid", None)
    elif bundles.get("train") is not None:
        train_dl = _make_loader(bundles["train"]["X"], bundles["train"]["y"], batch_size, include_targets=True)

    test_bundle = bundles.get("test")
    test_dl = _make_loader(test_bundle["X"], test_bundle["y"], batch_size, include_targets=True) if test_bundle is not None else valid_dl

    quant_bundle = bundles.get("quantization")
    quantization_dl = _make_loader(quant_bundle["X"], quant_bundle.get("y"), batch_size, include_targets=True) if quant_bundle is not None else None

    predict_bundle = bundles.get("predict")
    predict_dl = _make_loader(predict_bundle["X"], predict_bundle.get("y"), batch_size, include_targets=predict_bundle.get("y") is not None) if predict_bundle is not None else test_dl

    if train_bundle is not None:
        print(f"[INFO] : Split `train` sample count: {len(train_bundle['X'])}")
    if bundles.get("valid") is not None:
        print(f"[INFO] : Split `valid` sample count: {len(bundles['valid']['X'])}")
    if bundles.get("test") is not None:
        print(f"[INFO] : Split `test` sample count: {len(bundles['test']['X'])}")
    if bundles.get("quantization") is not None:
        print(f"[INFO] : Split `quantization` sample count: {len(bundles['quantization']['X'])}")
    if bundles.get("predict") is not None:
        print(f"[INFO] : Split `predict` sample count: {len(bundles['predict']['X'])}")

    if train_dl is not None:
        print(f"[INFO] : DataLoader `train` batches: {len(train_dl)}")
    if valid_dl is not None:
        print(f"[INFO] : DataLoader `valid` batches: {len(valid_dl)}")
    if test_dl is not None and test_dl is not valid_dl:
        print(f"[INFO] : DataLoader `test` batches: {len(test_dl)}")
    if predict_dl is not None:
        print(f"[INFO] : DataLoader `predict` batches: {len(predict_dl)}")

    return {
        "X": X,
        "y": y,
        "splits": splits,
        "train": train_dl,
        "valid": valid_dl,
        "test": test_dl,
        "quantization": quantization_dl,
        "predict": predict_dl,
    }


class TsaiRegressionDataset:
    """Dataset wrapper that dispatches to Monash or external NPZ loading.

    Attributes:
        cfg: Parsed runtime configuration used to resolve dataset paths and splits.
    """

    def __init__(self, cfg: DictConfig):
        """Initialize with the runtime configuration.

        Args:
            cfg: Parsed runtime configuration object.
        """
        self.cfg = cfg

    def load(self) -> dict:
        """Load the dataset and return dataloaders and raw arrays.

        Returns:
            dict: Keys include ``"X"``, ``"y"``, ``"splits"``, ``"train"``,
                ``"valid"``, ``"test"``, ``"quantization"``, and ``"predict"``.
        """
        dataset_list = list(tsai_external.get_Monash_regression_list())
        dataset_id = self.cfg.dataset.dataset_id
        if dataset_id in dataset_list:
            data = _prepare_monash_regression_data(self.cfg, dataset_id)
            dls = data.dls
            train_dl = getattr(dls, "train", None)
            valid_dl = getattr(dls, "valid", None)
            test_dl = valid_dl
            predict_dl = valid_dl

            quantization_dl = _build_monash_quantization_dl(self.cfg, data, train_dl)

            if train_dl is not None:
                print(f"[INFO] : DataLoader `train` batches: {len(train_dl)}")
            if valid_dl is not None:
                print(f"[INFO] : DataLoader `valid` batches: {len(valid_dl)}")
            if quantization_dl is not None:
                print(f"[INFO] : DataLoader `quantization` batches: {len(quantization_dl)}")

            return {
                "X": data.X,
                "y": data.y,
                "splits": data.splits,
                "train": train_dl,
                "valid": valid_dl,
                "test": test_dl,
                "quantization": quantization_dl,
                "predict": predict_dl
            }
        else:
            return _load_non_monash_regression_data(self.cfg)
