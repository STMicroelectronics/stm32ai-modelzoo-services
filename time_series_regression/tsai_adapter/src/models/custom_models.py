# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Custom time series regression architectures for the TSR pipeline.

To add a new architecture:
1. Define a ``torch.nn.Module`` subclass that accepts ``c_in`` and ``c_out``
   as the first two constructor arguments.
2. Register it in ``models.py`` by importing it and adding an entry to
   ``_MODEL_SPECS``.
See ``docs/tuto/how_to_add_a_model.md`` for the full walkthrough.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SimpleCNN1dRegressor(nn.Module):
    """Lightweight stacked 1-D CNN backbone with a linear regression head.

    The architecture is a stack of ``depth`` identical blocks
    ``(Conv1d → BatchNorm1d → ReLU)`` followed by global-average-pooling and a
    fully-connected head. It natively supports any number of regression targets
    through the ``c_out`` argument.

    Args:
        c_in: Number of input channels (sensor variables).
        c_out: Number of regression outputs (targets).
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
            Tensor of shape ``(batch, c_out)``.
        """
        x = self.backbone(x)
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        return self.head(x)


class DeepPMSM_CNN(nn.Module):
    """Replication of the best CNN found by BayesOpt in the deep-pmsm paper.

    Architecture (from ``get_predefined_model()`` in cnn_model_utils.py):
      - Conv1d(c_in → nf, kernel=2, causal padding, dilation=1) + ReLU
      - Conv1d(nf → nf, kernel=2, causal padding, dilation=2) + ReLU
      - Residual shortcut: Conv1d(c_in → nf, kernel=1, dilation=2)
      - Add(main + shortcut)
      - GlobalMaxPool1d
      - Linear(nf → c_out)

    Key differences vs SimpleCNN1dRegressor:
      - Causal dilated convolutions (no future leakage)
      - Residual skip connection (1×1 projection)
      - No BatchNorm (BN was commented out in the published best model)
      - GlobalMaxPool instead of GlobalAvgPool

    Reference:
        Kirchgässner et al., "Estimating Electric Motor Temperatures with Deep
        Residual Machine Learning", IEEE TPEL 2021.
        https://ieeexplore.ieee.org/document/9296842

    Args:
        c_in:  Number of input channels (sensor + EWMA features).
        c_out: Number of regression outputs (1 = single target, 4 = multi).
        nf:    Number of conv filters. Paper best model used 126. Default 126.
        ks:    Kernel size for main conv layers. Paper used 2. Default 2.
        fc_dropout: Dropout before linear head. Default 0.0.
    """

    def __init__(
        self,
        c_in: int,
        c_out: int,
        nf: int = 126,
        ks: int = 2,
        fc_dropout: float = 0.0,
    ):
        super().__init__()
        pad1 = (ks - 1) * 1          # causal padding for dilation=1
        pad2 = (ks - 1) * 2          # causal padding for dilation=2

        self.conv1 = nn.Conv1d(c_in, nf, kernel_size=ks, padding=pad1, dilation=1)
        self.conv2 = nn.Conv1d(nf,   nf, kernel_size=ks, padding=pad2, dilation=2)
        # 1×1 projection shortcut from input to residual output
        self.shortcut = nn.Conv1d(c_in, nf, kernel_size=1, padding=pad2, dilation=2)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(fc_dropout)
        self.head = nn.Linear(nf, c_out)

    def _causal_trim(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        """Remove extra timesteps added by causal padding (keep only last target_len)."""
        return x[:, :, :target_len]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass.

        Args:
            x: Input tensor of shape ``(batch, c_in, seq_len)``.

        Returns:
            Tensor of shape ``(batch, c_out)``.
        """
        seq_len = x.shape[-1]

        # Main branch
        y = self.act(self._causal_trim(self.conv1(x), seq_len))
        y = self.act(self._causal_trim(self.conv2(y), seq_len))

        # Shortcut branch
        sc = self._causal_trim(self.shortcut(x), seq_len)

        # Residual add
        y = y + sc

        # Global max pool → head
        y = self.pool(y).squeeze(-1)
        y = self.dropout(y)
        return self.head(y)
