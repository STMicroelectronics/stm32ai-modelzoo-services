# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _normalize_regression_outputs(values):
    """Normalize regression arrays to shape ``(num_samples, num_outputs)``.

    Args:
        values: Array-like of shape ``(n,)`` or ``(n, k)``.

    Returns:
        np.ndarray: Array of shape ``(n, k)`` where ``k >= 1``.
    """
    array = np.asarray(values)
    if array.ndim == 1:
        return array[:, None]
    return array.reshape(array.shape[0], -1)

def compute_metrics(preds_np, targs_np):
    """Compute regression metrics from model predictions and targets.

    Args:
        preds_np: Prediction array of shape ``(n,)`` or ``(n, k)``.
        targs_np: Target array of shape ``(n,)`` or ``(n, k)``.

    Returns:
        dict: Metrics dictionary with keys ``"mae"``, ``"rmse"``,
            ``"r_squared"``, ``"mae_per_target"``, ``"rmse_per_target"``,
            and ``"r_squared_per_target"``.
    """
    preds_2d = _normalize_regression_outputs(preds_np)
    targs_2d = _normalize_regression_outputs(targs_np)
    if preds_2d.shape[1] != targs_2d.shape[1]:
        raise ValueError(
            "Predictions and targets must have the same number of outputs; "
            f"got {preds_2d.shape[1]} and {targs_2d.shape[1]}. Check that the "
            "dataset's target array matches the model's output width (e.g. a "
            "multi-target model needs a target file with one real column per output, "
            "not a single-output file)."
        )

    diff = preds_2d - targs_2d
    mae_value = float(np.mean(np.abs(diff)))
    rmse_value = float(np.sqrt(np.mean(diff * diff)))
    mae_per_target = np.mean(np.abs(diff), axis=0)
    rmse_per_target = np.sqrt(np.mean(diff * diff, axis=0))
    ss_res = np.sum((targs_2d - preds_2d) ** 2, axis=0)
    target_mean = np.mean(targs_2d, axis=0)
    ss_tot = np.sum((targs_2d - target_mean) ** 2, axis=0)

    r_squared_per_output = np.empty_like(ss_res, dtype=np.float64)
    zero_variance_mask = ss_tot <= np.finfo(np.float32).eps
    r_squared_per_output[zero_variance_mask] = np.where(
        ss_res[zero_variance_mask] <= np.finfo(np.float32).eps,
        1.0,
        0.0,
    )
    r_squared_per_output[~zero_variance_mask] = 1.0 - (ss_res[~zero_variance_mask] / ss_tot[~zero_variance_mask])
    r_squared_value = float(np.mean(r_squared_per_output))
    
    return {
        "mae": mae_value,
        "rmse": rmse_value,
        "r_squared": r_squared_value,
        "mae_per_target": mae_per_target.tolist(),
        "rmse_per_target": rmse_per_target.tolist(),
        "r_squared_per_target": r_squared_per_output.tolist(),
    }


def iter_target_metrics(metrics):
    """Yield per-target metrics only when there is more than one target.

    Args:
        metrics: Dictionary returned by :func:`compute_metrics`.

    Yields:
        tuple: ``(target_index, mae, rmse, r_squared)`` for each target.
    """
    if len(metrics["mae_per_target"]) <= 1:
        return ()

    return (
        (target_index, mae_value, rmse_value, r_squared_value)
        for target_index, (mae_value, rmse_value, r_squared_value) in enumerate(
            zip(metrics["mae_per_target"], metrics["rmse_per_target"], metrics["r_squared_per_target"])
        )
    )

def prediction_scatter(scatter_path, preds_np, targs_np, split_name: str) -> None:
    """Save target-vs-prediction scatter plot(s) for regression outputs.

    Args:
        scatter_path: Directory path where PNG plots are saved.
        preds_np: Prediction array.
        targs_np: Target array.
        split_name: Split name used in figure title.

    Returns:
        None
    """
    preds_2d = _normalize_regression_outputs(preds_np)
    targs_2d = _normalize_regression_outputs(targs_np)
    num_outputs = preds_2d.shape[1]

    for output_index in range(num_outputs):
        figure, axis = plt.subplots(figsize=(6, 6))
        preds_column = preds_2d[:, output_index]
        targs_column = targs_2d[:, output_index]
        axis.scatter(targs_column, preds_column, alpha=0.35, s=10)
        min_v = float(min(np.min(targs_column), np.min(preds_column)))
        max_v = float(max(np.max(targs_column), np.max(preds_column)))
        axis.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1)
        axis.set_xlabel("Target")
        axis.set_ylabel("Prediction")
        if num_outputs == 1:
            axis.set_title("Prediction vs Target")
        else:
            axis.set_title(f"Output {output_index}")
        axis.grid(True)

        if num_outputs == 1:
            output_path = scatter_path / "Predictions_vs_Targets.png"
            figure.suptitle(f"Predictions vs Targets ({split_name})")
        else:
            output_path = scatter_path / f"Predictions_vs_Targets_output_{output_index}.png"
            figure.suptitle(f"Predictions vs Targets ({split_name}, output {output_index})")

        figure.tight_layout()
        figure.savefig(output_path)
        plt.close(figure)