# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Shared prediction outputs (table, CSV, plots, metrics) for the TSC predictors."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tabulate import tabulate

from common.utils import log_to_file
from time_series_classification.tsai_adapter.src.evaluation.eval_utils import (
    compute_metrics,
    log_metrics_to_file,
    log_metrics_to_mlflow,
    plot_confusion_matrix,
    print_metrics,
)

DISPLAY_ROWS_LIMIT = 100


def _labels(n_classes, class_names):
    if class_names and len(class_names) == n_classes:
        return [str(name) for name in class_names]
    return [str(i) for i in range(n_classes)]


def format_prediction_table(probs, targets, class_names):
    """Build the terminal table for the first ``DISPLAY_ROWS_LIMIT`` predictions.

    Columns: sample index, predicted class id/label, confidence (probability of the predicted
    class) and, when targets are available, the true label and whether the prediction is correct.
    """
    labels = _labels(probs.shape[1], class_names)
    pred_ids = np.argmax(probs, axis=1)
    headers = ["sample_index", "predicted_class", "predicted_label", "confidence"]
    if targets is not None:
        headers += ["true_label", "correct"]
    rows = []
    for index in range(min(DISPLAY_ROWS_LIMIT, len(probs))):
        row = [index, int(pred_ids[index]), labels[pred_ids[index]], round(float(probs[index, pred_ids[index]]), 6)]
        if targets is not None:
            row += [labels[int(targets[index])], bool(pred_ids[index] == targets[index])]
        rows.append(row)
    return tabulate(rows, headers=headers, tablefmt="grid", showindex=False)


def save_prediction_csv(output_dir, probs, targets, class_names, split_name):
    """Save every prediction (class id, label, confidence, per-class probabilities) as a CSV file."""
    labels = _labels(probs.shape[1], class_names)
    pred_ids = np.argmax(probs, axis=1)
    path = Path(output_dir) / f"predictions_{split_name}.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = ["sample_index", "predicted_class", "predicted_label", "confidence"]
        header += [f"probability_{label}" for label in labels]
        if targets is not None:
            header += ["true_class", "true_label"]
        writer.writerow(header)
        for index in range(len(probs)):
            row = [index, int(pred_ids[index]), labels[pred_ids[index]], float(probs[index, pred_ids[index]])]
            row += [float(p) for p in probs[index]]
            if targets is not None:
                row += [int(targets[index]), labels[int(targets[index])]]
            writer.writerow(row)
    return path


def save_prediction_plots(output_dir, probs, targets, class_names, split_name):
    """Save the predicted-class distribution and, when targets exist, the confusion matrix.

    Returns:
        tuple: ``(plot_paths, metrics)``; ``metrics`` is ``None`` without targets.
    """
    labels = _labels(probs.shape[1], class_names)
    counts = np.bincount(np.argmax(probs, axis=1), minlength=len(labels))
    figure, axis = plt.subplots(figsize=(max(6.0, 0.4 * len(labels) + 3.0), 4.5))
    axis.bar(np.arange(len(labels)), counts)
    axis.set_xticks(np.arange(len(labels)))
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("Number of samples")
    axis.set_title(f"Predicted class distribution ({split_name})")
    axis.grid(True, axis="y")
    figure.tight_layout()
    distribution_path = Path(output_dir) / f"prediction_class_distribution_{split_name}.png"
    figure.savefig(distribution_path)
    plt.close(figure)
    plot_paths = [distribution_path]

    metrics = None
    if targets is not None:
        metrics = compute_metrics(probs, targets)
        plot_paths.append(
            plot_confusion_matrix(
                output_dir, metrics, split_name, class_names, file_name=f"prediction_confusion_matrix_{split_name}.png"
            )
        )
    return plot_paths, metrics


def report_predictions(cfg, probs, targets, class_names, split_name="predict"):
    """Print the preview table, save CSV/plots, and log metrics when targets are available.

    Returns:
        dict: ``{"split", "prediction_plot_paths", "prediction_csv_path", "metrics"}``.
    """
    print(f"[INFO] : Displaying the first {min(DISPLAY_ROWS_LIMIT, len(probs))} prediction rows.")
    print(format_prediction_table(probs, targets, class_names))

    csv_path = save_prediction_csv(cfg.output_dir, probs, targets, class_names, split_name)
    plot_paths, metrics = save_prediction_plots(cfg.output_dir, probs, targets, class_names, split_name)
    if metrics is not None:
        print_metrics(f"Prediction {split_name}", metrics, class_names)
        log_metrics_to_mlflow(f"prediction_{split_name}", metrics)
        log_metrics_to_file(cfg.output_dir, f"prediction on {split_name} split", metrics, class_names)
    log_to_file(cfg.output_dir, f"Prediction split : {split_name}")
    log_to_file(cfg.output_dir, f"Prediction CSV : {csv_path}")
    for plot_path in plot_paths:
        log_to_file(cfg.output_dir, f"Prediction plot : {plot_path}")
    print(f"[INFO] : Saved predictions to {csv_path} and plot(s) to {[str(p) for p in plot_paths]}")
    return {
        "split": split_name,
        "prediction_plot_paths": plot_paths,
        "prediction_csv_path": csv_path,
        "metrics": metrics,
    }
