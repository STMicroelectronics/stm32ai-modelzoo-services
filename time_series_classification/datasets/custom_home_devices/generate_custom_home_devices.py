# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/
"""Build the custom home devices dataset by merging UCR appliance datasets.

* ``SmallKitchenAppliances`` -> Kettle, Microwave, Toaster (Microwave is omitted)
* ``LargeKitchenAppliances`` -> Washing Machine, Tumbler, Dishwasher
* ``RefrigerationDevices``   -> Fridge/Freezer, Refrigerator, Upright Freezer (only Fridge/Freezer is included)

(in the order of the original UCR class labels 1, 2, 3). Every sample is one day of power consumption of a single
appliance, 720 time steps, 1 channel.

The original UCR TRAIN/TEST splits are preserved; samples from each source TRAIN split are concatenated into
``train.npz``, and samples from each source TEST split into ``test.npz``. No validation file is written: use
``dataset.validation_split`` to hold out part of the training set.
Every file holds ``X`` of shape ``(N, 1, 720)`` and the string labels ``y`` (the appliance names).
The class order is also written to ``class_names.json``; pass it as ``dataset.class_names``.

Samples with appliance classes outside the six classes above are discarded.
The dataset is written to ``datasets/custom_home_devices``.

Usage (from the ``time_series_classification`` folder)::

    python datasets/custom_home_devices/generate_custom_home_devices.py

The UCR datasets are downloaded through tsai (internet access required) into the
temporary cache in this folder by default. The temporary cache is removed after
the generated arrays have been loaded into memory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import urllib.request

import numpy as np
from tsai.data import external as tsai_external

# UCR dataset -> appliance names of its class labels "1", "2", "3".
SOURCES = {
    "SmallKitchenAppliances": ["Kettle", "Microwave", "Toaster"],
    "LargeKitchenAppliances": ["Washing Machine", "Tumbler", "Dishwasher"],
    "RefrigerationDevices": ["Fridge/Freezer", "Refrigerator", "Upright Freezer"],
}
CLASS_NAMES = [
    "Kettle",
    "Toaster",
    "Washing Machine",
    "Tumbler",
    "Dishwasher",
    "Fridge/Freezer",
]


def _install_download_user_agent() -> None:
    """Use the same request headers as the time-series classification dataset loader."""
    user_agent = os.getenv("TSAI_USER_AGENT", "stm32ai-modelzoo-services/time_series_classification")
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", user_agent), ("Accept", "*/*")]
    urllib.request.install_opener(opener)


def load_merged(cache_dir: Path, sources: dict[str, list[str]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Download the UCR datasets, name the classes and concatenate the TRAIN and TEST files separately.

    Only the six appliances listed in ``CLASS_NAMES`` are retained.
    """
    _install_download_user_agent()
    parts = {"train": ([], []), "test": ([], [])}
    for ucr_name, names in sources.items():
        X_train, y_train, X_test, y_test = tsai_external.get_UCR_data(
            ucr_name, path=str(cache_dir), parent_dir="", on_disk=False, split_data=True
        )
        if X_train is None:
            raise SystemExit(f"Could not download the UCR dataset {ucr_name}. Check your internet connection.")
        for split, X, y in (("train", X_train, y_train), ("test", X_test, y_test)):
            labels = y.astype(str)
            if set(labels) != {"1", "2", "3"}:
                raise SystemExit(f"Unexpected class labels {sorted(set(labels))} in the {split} split of {ucr_name}.")
            named = np.array([names[int(label) - 1] for label in labels])
            keep = np.isin(named, CLASS_NAMES)
            parts[split][0].append(X.astype(np.float32)[keep])
            parts[split][1].append(named[keep])
    return {split: (np.concatenate(X), np.concatenate(y)) for split, (X, y) in parts.items()}


def _print_split_summary(
    split_name: str,
    X: np.ndarray,
    y: np.ndarray,
    source_by_class: dict[str, str],
) -> None:
    print(f"\n{split_name.title()} set")
    print(f"  Input X:  shape={X.shape}, dtype={X.dtype}")
    output_dtype = f"str ({y.dtype})" if y.dtype.kind == "U" else str(y.dtype)
    print(f"  Output y: shape={y.shape}, dtype={output_dtype}")
    print("  Per-class samples:")
    print(f"    {'Class':<20} {'Source dataset':<28} {'Samples':>8}")
    for class_name in CLASS_NAMES:
        count = int(np.count_nonzero(y == class_name))
        print(f"    {class_name:<20} {source_by_class[class_name]:<28} {count:>8,}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Parent folder for the temporary UCR cache (defaults to this script's folder).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent
    )
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ucr-cache-", dir=args.cache_dir) as cache_dir:
        splits = load_merged(Path(cache_dir), SOURCES)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "class_names.json").write_text(json.dumps(CLASS_NAMES, indent=2))
    source_by_class = {
        class_name: source
        for source, class_names in SOURCES.items()
        for class_name in class_names
        if class_name in CLASS_NAMES
    }
    for name in ("test", "train"):
        X, y = splits[name]
        archive_path = args.output_dir / f"{name}.npz"
        np.savez(archive_path, X=X, y=y)
        _print_split_summary(name, X, y, source_by_class)


if __name__ == "__main__":
    main()
