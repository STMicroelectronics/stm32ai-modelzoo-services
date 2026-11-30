# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Classification metrics, logging helpers and plots for the TSC pipeline."""

from pathlib import Path

import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import mlflow
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from common.utils import log_to_file

# Per-class metrics are logged to MLflow / drawn on the confusion matrix only up to this many classes.
MAX_DETAILED_CLASSES = 20

SCALAR_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
)


def softmax(logits):
    """Numerically stable softmax along the last axis."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _safe_divide(numerator, denominator):
    """Element-wise division returning 0 where the denominator is 0."""
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    out = np.zeros_like(numerator, dtype=np.float64)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def compute_metrics(probs_np, targs_np):
    """Compute classification metrics from class probabilities and integer targets.

    Args:
        probs_np: Class probabilities of shape ``(n, k)`` (softmax output).
        targs_np: Integer class ids of shape ``(n,)`` (or ``(n, 1)``).

    Returns:
        dict: Scalar metrics (``loss`` — cross-entropy, ``accuracy``, ``balanced_accuracy``,
            macro/weighted ``precision``/``recall``/``f1``), the ``confusion_matrix``
            (rows = true class, columns = predicted class) and per-class lists
            (``precision_per_class``, ``recall_per_class``, ``f1_per_class``, ``support_per_class``).

    Raises:
        ValueError: If shapes are inconsistent or fewer than 2 classes are predicted.
    """
    probs = np.asarray(probs_np, dtype=np.float64)
    targs = np.asarray(targs_np).reshape(-1).astype(np.int64)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError(
            f"Predictions must have shape (n, k) with k >= 2 classes; got {probs.shape}. "
            "Check that the model output width equals the number of classes."
        )
    if len(probs) != len(targs):
        raise ValueError(f"Got {len(probs)} predictions but {len(targs)} targets.")
    n_classes = probs.shape[1]
    if targs.min() < 0 or targs.max() >= n_classes:
        raise ValueError(
            f"Target class ids must be in [0, {n_classes - 1}] (model output width); "
            f"got range [{targs.min()}, {targs.max()}]. Check `dataset.class_names` and the dataset labels."
        )

    preds = np.argmax(probs, axis=1)
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(confusion, (targs, preds), 1)

    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    precision = _safe_divide(true_positive, predicted)
    recall = _safe_divide(true_positive, support)
    f1 = _safe_divide(2 * precision * recall, precision + recall)

    present = (support > 0) | (predicted > 0)
    has_support = support > 0
    weights = _safe_divide(support, np.array(support.sum()))
    loss = float(-np.mean(np.log(np.clip(probs[np.arange(len(targs)), targs], 1e-12, 1.0))))

    return {
        "loss": loss,
        "accuracy": float(true_positive.sum() / len(targs)),
        "balanced_accuracy": float(np.mean(recall[has_support])),
        "precision_macro": float(np.mean(precision[present])),
        "recall_macro": float(np.mean(recall[present])),
        "f1_macro": float(np.mean(f1[present])),
        "precision_weighted": float(np.sum(precision * weights)),
        "recall_weighted": float(np.sum(recall * weights)),
        "f1_weighted": float(np.sum(f1 * weights)),
        "confusion_matrix": confusion.tolist(),
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "support_per_class": support.astype(np.int64).tolist(),
    }


def class_display_names(metrics, class_names=None):
    """Return one display name per class (falls back to the class index)."""
    n_classes = len(metrics["support_per_class"])
    if class_names and len(class_names) == n_classes:
        return [str(name) for name in class_names]
    return [str(i) for i in range(n_classes)]


def iter_class_metrics(metrics, class_names=None):
    """Yield ``(index, name, precision, recall, f1, support)`` for each class."""
    names = class_display_names(metrics, class_names)
    for index, name in enumerate(names):
        yield (
            index,
            name,
            metrics["precision_per_class"][index],
            metrics["recall_per_class"][index],
            metrics["f1_per_class"][index],
            metrics["support_per_class"][index],
        )


def log_metrics_to_mlflow(prefix, metrics, include_loss=True):
    """Log scalar metrics (and per-class F1 for up to 20 classes) under ``<prefix>_<metric>``."""
    names = (("loss",) if include_loss else ()) + SCALAR_METRICS
    for name in names:
        mlflow.log_metric(f"{prefix}_{name}", float(metrics[name]))
    if len(metrics["support_per_class"]) <= MAX_DETAILED_CLASSES:
        for index, f1_value in enumerate(metrics["f1_per_class"]):
            mlflow.log_metric(f"{prefix}_class_{index}_f1", float(f1_value))


def format_metrics_line(metrics):
    """One-line summary of the main metrics."""
    return (
        f"accuracy={metrics['accuracy']:.4f}, balanced_accuracy={metrics['balanced_accuracy']:.4f}, "
        f"f1_macro={metrics['f1_macro']:.4f}, precision_macro={metrics['precision_macro']:.4f}, "
        f"recall_macro={metrics['recall_macro']:.4f}, loss={metrics['loss']:.4f}"
    )


def print_metrics(label, metrics, class_names=None):
    """Print the main metrics and, up to 20 classes, the per-class table."""
    print(f"{label} {format_metrics_line(metrics)}")
    if len(metrics["support_per_class"]) <= MAX_DETAILED_CLASSES:
        for index, name, precision, recall, f1, support in iter_class_metrics(metrics, class_names):
            print(
                f"{label} class_{index} ({name}): precision={precision:.4f}, "
                f"recall={recall:.4f}, f1={f1:.4f}, support={support}"
            )


def log_metrics_to_file(output_dir, label, metrics, class_names=None):
    """Write the main metrics (and per-class lines up to 20 classes) to the run log file."""
    log_to_file(output_dir, f"Accuracy of {label} : {metrics['accuracy']:.6f}")
    log_to_file(output_dir, f"Balanced accuracy of {label} : {metrics['balanced_accuracy']:.6f}")
    log_to_file(output_dir, f"F1 macro of {label} : {metrics['f1_macro']:.6f}")
    log_to_file(output_dir, f"Precision macro of {label} : {metrics['precision_macro']:.6f}")
    log_to_file(output_dir, f"Recall macro of {label} : {metrics['recall_macro']:.6f}")
    log_to_file(output_dir, f"F1 weighted of {label} : {metrics['f1_weighted']:.6f}")
    log_to_file(output_dir, f"Loss of {label} : {metrics['loss']:.6f}")
    if len(metrics["support_per_class"]) <= MAX_DETAILED_CLASSES:
        for index, name, precision, recall, f1, support in iter_class_metrics(metrics, class_names):
            log_to_file(
                output_dir,
                f"Class {index} ({name}) metrics of {label} : precision={precision:.6f}, "
                f"recall={recall:.6f}, f1={f1:.6f}, support={support}",
            )


def plot_confusion_matrix(output_dir, metrics, split_name, class_names=None, file_name="Confusion_matrix.png"):
    """Save the confusion matrix, normalized per true class (each row sums to 1), as a PNG.

    Each cell is the fraction of the samples of the true class (row) predicted as the column class,
    so the values lie in [0, 1] and the diagonal holds the per-class recall.

    Args:
        output_dir: Directory where the PNG is written.
        metrics: Dictionary returned by :func:`compute_metrics`.
        split_name: Split name used in the figure title.
        class_names: Optional class labels used for the axis ticks.
        file_name: Output file name.

    Returns:
        Path: Path of the saved figure.
    """
    confusion = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    n_classes = confusion.shape[0]
    normalised = _safe_divide(confusion, confusion.sum(axis=1, keepdims=True))
    names = class_display_names(metrics, class_names)

    size = min(max(5.0, 0.7 * n_classes + 3.0), 16.0)
    figure, axis = plt.subplots(figsize=(size, size))
    image = axis.imshow(normalised, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    if n_classes <= MAX_DETAILED_CLASSES:
        axis.set_xticks(np.arange(n_classes))
        axis.set_yticks(np.arange(n_classes))
        axis.set_xticklabels(names, rotation=45, ha="right")
        axis.set_yticklabels(names)
        for row in range(n_classes):
            for col in range(n_classes):
                axis.text(
                    col, row, f"{normalised[row, col]:.2f}", ha="center", va="center",
                    color="white" if normalised[row, col] > 0.5 else "black",
                )
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(f"Normalized confusion matrix ({split_name}) - accuracy {metrics['accuracy']:.3f}")
    figure.tight_layout()
    output_path = Path(output_dir) / file_name
    figure.savefig(output_path)
    plt.close(figure)
    return output_path
