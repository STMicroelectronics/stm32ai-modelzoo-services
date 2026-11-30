# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Custom time series classification architectures for the TSC pipeline.

To add a new architecture:
1. Define a ``torch.nn.Module`` subclass that accepts ``c_in`` and ``c_out``
   (number of classes) as the first two constructor arguments and returns class
   logits of shape ``(batch, c_out)``.
2. Register it in ``models.py`` by importing it and adding an entry to
   ``_CUSTOM_MODEL_SPECS``.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SimpleCNN1dClassifier(nn.Module):
    """Lightweight stacked 1-D CNN backbone with a linear classification head.

    The architecture is a stack of ``depth`` identical blocks
    ``(Conv1d → BatchNorm1d → ReLU)`` followed by global-average-pooling and a
    fully-connected head that outputs one logit per class.

    Args:
        c_in: Number of input channels (variables of the time series).
        c_out: Number of classes.
        nf: Number of convolutional filters per layer. Default 64.
        ks: Convolutional kernel size (odd numbers recommended). Default 7.
        depth: Number of stacked conv blocks. Default 3.
        fc_dropout: Dropout probability applied before the linear head. Default 0.0.
    """

    def __init__(
        self,
        c_in: int,
        c_out: int,
        nf: int = 64,
        ks: int = 7,
        depth: int = 3,
        fc_dropout: float = 0.0,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = c_in
        for _ in range(depth):
            layers += [
                nn.Conv1d(in_ch, nf, kernel_size=ks, padding=ks // 2),
                nn.BatchNorm1d(nf),
                nn.ReLU(inplace=True),
            ]
            in_ch = nf
        self.backbone = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(fc_dropout)
        self.head = nn.Linear(nf, c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass.

        Args:
            x: Input tensor of shape ``(batch, c_in, seq_len)``.

        Returns:
            Class logits of shape ``(batch, c_out)``.
        """
        x = self.backbone(x)
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        return self.head(x)
