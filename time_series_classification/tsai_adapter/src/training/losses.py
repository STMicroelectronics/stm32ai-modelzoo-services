# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""
losses.py — Classification loss functions for the TSC pipeline.
"""
from __future__ import annotations

import numpy as np
import torch
from fastai.losses import CrossEntropyLossFlat

SUPPORTED_LOSSES = ("cross_entropy", "weighted_cross_entropy")


class ClassificationCrossEntropyLoss(CrossEntropyLossFlat):
    """Cross-entropy on integer class ids, optionally class-weighted and/or label-smoothed.

    Subclasses fastai's ``CrossEntropyLossFlat`` so that ``Learner.get_preds`` still applies
    a softmax to the logits and returns probabilities. The class weights are moved to the
    device of the predictions on every call.

    Args:
        weight: Optional tensor of shape ``(n_classes,)`` with per-class loss weights.
        label_smoothing: Label smoothing factor in ``[0, 1)``.
    """

    def __init__(self, weight: torch.Tensor | None = None, label_smoothing: float = 0.0) -> None:
        super().__init__(weight=weight, label_smoothing=float(label_smoothing))

    def __call__(self, inp, targ, **kwargs):
        if self.func.weight is not None and self.func.weight.device != inp.device:
            self.func.to(inp.device)
        return super().__call__(inp, targ, **kwargs)

    def __repr__(self) -> str:
        weighted = self.func.weight is not None
        return f"ClassificationCrossEntropyLoss(weighted={weighted}, label_smoothing={self.func.label_smoothing})"


def balanced_class_weights(y_train: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse-frequency class weights ``n / (k * count_c)`` computed on the training split."""
    counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=n_classes).astype(np.float64)
    weights = len(y_train) / (n_classes * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


def build_loss_func(
    loss_name: str,
    y_train: np.ndarray,
    n_classes: int,
    label_smoothing: float = 0.0,
) -> ClassificationCrossEntropyLoss:
    """Build the training loss.

    Args:
        loss_name: ``"cross_entropy"`` or ``"weighted_cross_entropy"`` (inverse-frequency class
            weights, useful for imbalanced datasets).
        y_train: Encoded training labels, used to compute the class weights.
        n_classes: Number of classes (model output width).
        label_smoothing: Label smoothing factor in ``[0, 1)``.

    Raises:
        ValueError: If ``loss_name`` is not supported.
    """
    if loss_name not in SUPPORTED_LOSSES:
        raise ValueError(f"Unsupported training loss `{loss_name}`. Supported values: {list(SUPPORTED_LOSSES)}")
    weight = balanced_class_weights(y_train, n_classes) if loss_name == "weighted_cross_entropy" else None
    return ClassificationCrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
