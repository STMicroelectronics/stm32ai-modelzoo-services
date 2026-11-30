# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""
losses.py — Custom loss functions for the TSR pipeline.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BalancedMSELoss(nn.Module):
    """Variance-normalised MSE for multi-target regression.

    Divides each target's squared error by its training-set variance before
    averaging, so all targets contribute equally to the gradient regardless
    of their absolute scale.  Predictions remain in the original physical
    units — no manual de-normalisation is needed at inference time.

    This is equivalent to training on per-column z-normalised targets while
    keeping the model head in the original-unit space.

    Args:
        y_std: Shape ``(n_targets,)`` — per-target standard deviations
               computed from the **training split only**.

    Example::

        y_std  = torch.tensor([3.62, 0.45])   # speed std, accel std
        loss_fn = BalancedMSELoss(y_std)
        loss = loss_fn(predictions, targets)
    """

    def __init__(self, y_std: torch.Tensor) -> None:
        super().__init__()
        # Register as buffer so it is moved automatically with .to(device)
        self.register_buffer("variance", y_std.float().pow(2).clamp(min=1e-8))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        sq_err = (pred - target).pow(2)    # (batch, n_targets)
        weighted = sq_err / self.variance  # per-target normalisation
        return weighted.mean()

    def __repr__(self) -> str:
        stds = self.variance.sqrt().tolist()
        return f"BalancedMSELoss(y_std=[{', '.join(f'{s:.4f}' for s in stds)}])"
