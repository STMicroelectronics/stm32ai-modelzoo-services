# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import csv
import subprocess
import sys
from pathlib import Path

import mlflow
import numpy as np


def to_numpy(value):
    """Convert tensors (including CUDA tensors) without retaining gradients."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def gaze_angles(value, batch_size):
    """Validate one pitch/yaw pair in radians per image."""
    angles = to_numpy(value).astype(np.float32, copy=False)
    if angles.ndim == 1 and batch_size == 1:
        angles = angles[None, :]
    elif angles.ndim > 2 and angles.shape[0] == batch_size:
        # ST Edge AI can retain singleton spatial dimensions in regression outputs.
        angles = angles.reshape(batch_size, -1)
    if angles.shape != (batch_size, 2):
        raise ValueError(f"Expected pitch/yaw shape ({batch_size}, 2), got {angles.shape}")
    if not np.isfinite(angles).all():
        raise ValueError("Gaze angles contain non-finite values")
    return angles


def unpack_gaze_batch(batch, require_labels=True):
    """Accept ETH-XGaze tuples, metadata dictionaries, or unlabeled images.

    PyTorch loaders already supply normalized NCHW images; do not rescale them
    again or infer their channel position from spatial dimensions.
    """
    metadata = {}
    labels = None
    if isinstance(batch, dict):
        images = batch["image"]
        labels = batch.get("gaze")
        metadata = batch
    elif isinstance(batch, (list, tuple)):
        images = batch[0]
        if len(batch) > 1:
            labels = batch[-1]
    else:
        images = batch

    images = to_numpy(images).astype(np.float32, copy=False)
    if images.ndim == 3:
        images = images[None, ...]
    if images.ndim != 4 or images.shape[1] not in (1, 3, 4):
        raise ValueError(f"Expected normalized NCHW image batch, got {images.shape}")
    if not np.isfinite(images).all():
        raise ValueError("Image batch contains non-finite values")
    if require_labels:
        if labels is None:
            raise ValueError(
                "Gaze evaluation requires face_gaze labels. The official ETH-XGaze "
                "test split is unlabeled; use dataset.data_dir for validation or "
                "set dataset.test_split to a labeled split such as 'val'."
            )
        labels = gaze_angles(labels, len(images))
    return np.ascontiguousarray(images), labels, metadata


def prediction_rows(predictions, labels, metadata, start_index):
    """Build the existing CSV schema, retaining available metadata."""
    def item(name, index, default):
        value = metadata.get(name)
        if value is None:
            return default
        if isinstance(value, str) or np.isscalar(value):
            return value
        return to_numpy(value)[index].item()

    return [
        {
            "subject": item("subject", index, ""),
            "frame_index": item("frame_index", index, start_index + index),
            "cam_index": item("cam_index", index, -1),
            "pred_pitch": float(prediction[0]),
            "pred_yaw": float(prediction[1]),
            "gt_pitch": float(label[0]),
            "gt_yaw": float(label[1]),
        }
        for index, (prediction, label) in enumerate(zip(predictions, labels))
    ]


def save_predictions_csv(rows, output_path):
    """Write gaze predictions and optional ground-truth angles to a CSV file."""
    fieldnames = ["subject", "frame_index", "cam_index", "pred_pitch", "pred_yaw"]
    if rows and "gt_pitch" in rows[0]:
        fieldnames.extend(("gt_pitch", "gt_yaw"))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
