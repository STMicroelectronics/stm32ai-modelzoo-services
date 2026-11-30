# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Monash regression dataset loader for the TSR tsai pipeline.

Handles Zenodo/fastdownload patching, local cache loading, downloading, and
building tsai dataloaders for Monash benchmark datasets.

Exported symbols
----------------
* _install_zenodo_user_agent
* _resolve_batch_size
* _prepare_monash_regression_data
* _build_monash_quantization_dl
* _load_local_monash_regression_data
"""

from __future__ import annotations

import os
from pathlib import Path
import urllib.request

import numpy as np
from omegaconf import DictConfig
import torch

import fastdownload.core as fastdownload_core
import requests
from fastai.data.load import DataLoader as FastaiDataLoader
from fastai.data.external import URLs
from torch.utils.data import TensorDataset
from tsai.basics import get_ts_dls
from tsai.data import external as tsai_external
from tsai.data.external import get_Monash_regression_data

from ._common import (
    TsaiRegressionData,
    _filter_monash_splits,
    _compute_standardization_params,
    _apply_standardization,
    _apply_windowing,
    _apply_fft,
)


def _install_zenodo_user_agent() -> None:
    """Install a default User-Agent for urllib-based downloads (Zenodo anti-bot)."""
    user_agent = os.getenv(
        "TSAI_USER_AGENT",
        "stm32ai-modelzoo-services/time_series_regression",
    )
    headers = {
        "User-Agent": user_agent,
        "Accept": "*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://zenodo.org/",
    }
    opener = urllib.request.build_opener()
    opener.addheaders = list(headers.items())
    urllib.request.install_opener(opener)

    if not hasattr(fastdownload_core, "_tsai_ua_patched"):
        fastdownload_core._tsai_ua_patched = True
        _orig_urlsave = fastdownload_core.urlsave

        def _urlsave_with_headers(url, dest=None, reporthook=None, headers_arg=None, timeout=None):
            if headers_arg is None:
                headers_arg = headers
            return _orig_urlsave(
                url,
                dest=dest,
                reporthook=reporthook,
                headers=headers_arg,
                timeout=timeout,
            )

        fastdownload_core.urlsave = _urlsave_with_headers

    if not hasattr(tsai_external, "_tsai_st_download_patched"):
        tsai_external._tsai_st_download_patched = True
        _orig_download_data = tsai_external.download_data

        def _validate_download(fname: Path) -> None:
            with open(fname, "rb") as handle:
                head = handle.read(512).lower()
            if b"<html" in head or b"403 forbidden" in head:
                fname.unlink(missing_ok=True)
                raise RuntimeError("Downloaded an HTML error page instead of dataset")

        def _download_via_requests(url: str, fname: Path, timeout_val: int) -> Path:
            fname.parent.mkdir(parents=True, exist_ok=True)
            with requests.get(
                url,
                headers=headers,
                stream=True,
                timeout=timeout_val,
                allow_redirects=True,
            ) as resp:
                resp.raise_for_status()
                with open(fname, "wb") as handle:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            _validate_download(fname)
            return fname

        def _download_data_with_retry(
            url,
            fname=None,
            c_key="archive",
            force_download=False,
            timeout=4,
            verbose=False,
        ):
            filename = Path(fname) if fname is not None else Path(URLs.path(url, c_key=c_key))
            if filename.exists() and not force_download:
                _validate_download(filename)
                return filename
            return _download_via_requests(url, filename, timeout)

        tsai_external.download_data = _download_data_with_retry


def _resolve_batch_size(cfg: DictConfig) -> int:
    """Read batch size from training config or return the default value.

    Args:
        cfg: Parsed runtime configuration.

    Returns:
        int: Batch size to use when building dataloaders.
    """
    if hasattr(cfg, "training") and hasattr(cfg.training, "batch_size") and cfg.training.batch_size:
        return int(cfg.training.batch_size)
    return 64


def _prepare_monash_regression_data(cfg: DictConfig, dataset_id) -> TsaiRegressionData:
    """Load local Monash data or download it, then build tsai dataloaders.

    Args:
        cfg: Parsed runtime configuration containing dataset and preprocessing settings.
        dataset_id: Monash dataset identifier string (e.g. ``"FloodModeling1"``).

    Returns:
        TsaiRegressionData: Container with ``X``, ``y``, ``splits``, and resolved dataloaders.

    Raises:
        ValueError: If the dataset cannot be loaded or all samples are invalid after filtering.
    """

    dataset_root = Path(cfg.dataset.dataset_path) / dataset_id
    print(f"[INFO] : Dataset id: {dataset_id}")
    print(f"[INFO] : Dataset root: {dataset_root}")

    X, y, splits = _load_local_monash_regression_data(cfg.dataset.dataset_path, dataset_id)

    if X is None or y is None or splits is None:
        print("[INFO] : Local dataset not found (or incomplete). Downloading from Monash repository...")
        _install_zenodo_user_agent()
        X, y, splits = get_Monash_regression_data(
            dataset_id,
            path=cfg.dataset.dataset_path,
            split_data=False,
            force_download=False,
            verbose=False,
        )
        print("[INFO] : Dataset downloaded successfully.")
    else:
        print(f"[INFO] : Using local dataset.")

    if X is None or y is None or splits is None:
        raise ValueError(f"Could not load regression dataset {dataset_id}")

    X, y, splits = _filter_monash_splits(X, y, splits, dataset_id)

    print(f"[INFO] : Raw X shape: {X.shape}, y shape: {y.shape}")

    if len(splits) == 0 or len(splits[0]) == 0:
        raise ValueError("Expected a non-empty training split at splits[0].")

    apply_fft = bool(getattr(cfg.preprocessing, "apply_fft", False))

    if apply_fft:
        print(f"[INFO] : Applying FFT preprocessing on time axis.")
        input_shape = getattr(getattr(cfg, "model", None), "input_shape", None)
        seq_len = int(input_shape[-1]) if input_shape else None
        X = _apply_fft(X, seq_len)
        print(f"[INFO] : Post-FFT X shape: {X.shape}")


    use_standardization = bool(getattr(cfg.preprocessing, "standardization", True))
    train_indices = np.asarray(splits[0], dtype=np.int64)

    if use_standardization:
        domain = "frequency" if apply_fft else "time"
        print(
            "[INFO] : Applying dataset-level standardization "
            f"(domain={domain})."
        )
        mean_val, std_val = _compute_standardization_params(
            X=X,
            train_indices=train_indices,
            domain=domain,
        )
        X = _apply_standardization(
            X=X,
            mean_val=mean_val,
            std_val=std_val,
            domain=domain,
        )

        if domain == "time":
            print(
                "[INFO] : Standardization stats (time): "
                "computed per-channel and shared across the time axis."
            )
        else:
            print(
                "[INFO] : Standardization stats (frequency): "
                "computed independently for each channel/bin pair."
            )
    else:
        print("[INFO] : Standardization disabled by configuration.")

    # ── Windowing for Monash data ──────────────────────────────────────────────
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
        split_names_map = ["train", "valid"]
        X_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        new_splits: list[np.ndarray] = []
        current_idx = 0
        for si, split_indices in enumerate(splits):
            sname = split_names_map[si] if si < len(split_names_map) else f"split_{si}"
            X_w, y_w = _apply_windowing(
                X[split_indices], y[split_indices],
                window_length, overlap, target_aggregation, sname,
            )
            n_new = len(X_w)
            X_parts.append(X_w)
            y_parts.append(y_w)
            new_splits.append(np.arange(current_idx, current_idx + n_new, dtype=np.int64))
            current_idx += n_new
            print(f"[INFO] : After windowing, split `{sname}`: {n_new} samples.")
        X = np.concatenate(X_parts, axis=0)
        y = np.concatenate(y_parts, axis=0)
        splits = tuple(new_splits)

    batch_size = _resolve_batch_size(cfg)
    dls = get_ts_dls(
        X,
        y,
        splits=splits,
        bs=batch_size,
        drop_last=False,
    )

    split_names = ["train", "valid"]
    for idx, split in enumerate(splits):
        split_name = split_names[idx] if idx < len(split_names) else f"split_{idx}"
        print(f"[INFO] : Split `{split_name}` sample count: {len(split)}")

    return TsaiRegressionData(
        X=X,
        y=y,
        splits=splits,
        dls=dls,
    )


def _build_monash_quantization_dl(
    cfg: DictConfig,
    data: TsaiRegressionData,
    train_dl,
):
    """Build a quantization dataloader from Monash training data.

    Args:
        cfg: Parsed runtime configuration.
        data: Loaded Monash dataset container.
        train_dl: The full training dataloader.

    Returns:
        The quantization dataloader, or ``None`` when ``quantization_split`` is 0.
    """
    quant_split = float(getattr(cfg.dataset, "quantization_split", 0.0) or 0.0)
    if quant_split == 0.0:
        return None
    if quant_split == 1.0:
        return train_dl
    train_X = data.X[data.splits[0]]
    train_y = data.y[data.splits[0]]
    rng = np.random.default_rng(int(getattr(cfg.dataset, "seed", 123)))
    quant_count = max(1, int(round(len(train_X) * quant_split)))
    quant_indices = rng.choice(len(train_X), size=quant_count, replace=False)
    x_tensor = torch.as_tensor(train_X[quant_indices], dtype=torch.float32)
    y_tensor = torch.as_tensor(train_y[quant_indices], dtype=torch.float32)
    batch_size = _resolve_batch_size(cfg)
    print(f"[INFO] : Split `quantization` sample count: {quant_count}")
    return FastaiDataLoader(
        TensorDataset(x_tensor, y_tensor),
        bs=batch_size, shuffle=False, drop_last=False, num_workers=0,
    )


def _load_local_monash_regression_data(dataset_path: str, dataset_id: str):
    """Load a Monash dataset from locally cached NumPy split files.

    Args:
        dataset_path: Root directory where datasets are stored.
        dataset_id: Monash dataset identifier (subfolder name).

    Returns:
        tuple: ``(X, y, splits)`` when the local files exist, otherwise
            ``(None, None, None)``.
    """
    root = Path(dataset_path) / dataset_id

    # Fallback: infer full arrays and splits from pre-split files.
    x_train_path = root / "X_train.npy"
    y_train_path = root / "y_train.npy"
    x_valid_path = root / "X_valid.npy"
    y_valid_path = root / "y_valid.npy"

    if x_train_path.is_file() and y_train_path.is_file() and x_valid_path.is_file() and y_valid_path.is_file():
        X_train = np.load(x_train_path, allow_pickle=True)
        y_train = np.load(y_train_path, allow_pickle=True)
        X_valid = np.load(x_valid_path, allow_pickle=True)
        y_valid = np.load(y_valid_path, allow_pickle=True)

        X_parts = [X_train, X_valid]
        y_parts = [y_train, y_valid]
        split_train = np.arange(0, len(X_train))
        split_valid = np.arange(len(X_train), len(X_train) + len(X_valid))
        splits = [split_train, split_valid]

        X = np.concatenate(X_parts, axis=0)
        y = np.concatenate(y_parts, axis=0)
        return X, y, tuple(splits)

    return None, None, None
