# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Gaze regression loss, metric accumulation, and training checkpoint helpers."""

import copy
import logging
import math
import os

import torch
import torch.nn as nn

from gaze_estimation.pt.src.utils.metrics import geodesic_loss


_logger = logging.getLogger("train")


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.sum = 0.0
        self.count = 0

    def update(self, value, count=1):
        self.val = float(value)
        self.sum += self.val * count
        self.count += count

    @property
    def avg(self):
        return self.sum / max(1, self.count)


class GazeRegressionLoss(nn.Module):
    """Ground-truth geodesic + SmoothL1 objective, with no teacher/KD path."""

    def __init__(self, lambda_geo=1.0, lambda_smooth=0.1, smooth_beta=0.1):
        super().__init__()
        self.lambda_geo = lambda_geo
        self.lambda_smooth = lambda_smooth
        self.smooth_l1 = nn.SmoothL1Loss(beta=smooth_beta)

    def components(self, prediction, target):
        if prediction.ndim != 2 or prediction.shape[-1] != 2 or prediction.shape != target.shape:
            raise ValueError(f"Expected matching gaze tensors (N, 2), got {tuple(prediction.shape)} and {tuple(target.shape)}")
        loss_geo = geodesic_loss(prediction, target)
        loss_smooth = self.smooth_l1(prediction, target)
        total = self.lambda_geo * loss_geo + self.lambda_smooth * loss_smooth
        return total, loss_geo, loss_smooth

    def forward(self, prediction, target):
        return self.components(prediction, target)[0]


class GECheckpointSaver:
    """Full training state checkpoints, retaining the service's saver interface."""

    def __init__(self, trainer):
        self.trainer = trainer
        self.best_metric = trainer.best_metric
        self.best_epoch = trainer.best_epoch

    def _save(self, path, epoch, metric, train_metrics=None, val_metrics=None):
        trainer = self.trainer
        state = {
            "epoch": epoch + 1, "next_epoch": epoch + 1, "version": 3,
            "model_state_dict": trainer._unwrap_model().state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "scheduler_state_dict": trainer.lr_scheduler.state_dict(),
            "scaler_state_dict": trainer.loss_scaler.state_dict(),
            "best_error": trainer.best_metric, "best_epoch": trainer.best_epoch,
            "bad_epochs": trainer.bad_epochs,
            "train_metrics": train_metrics, "val_metrics": val_metrics,
            "args": vars(trainer.args),
            "config": copy.deepcopy(trainer.config_dict),
            "rng_state": trainer._rng_state(),
        }
        # All tensors are serialized by torch; only load trusted checkpoint files.
        temporary = path + ".tmp"
        torch.save(state, temporary)
        os.replace(temporary, path)

    def save_checkpoint(self, epoch, metric=None, metric_ema=None,
                        train_metrics=None, val_metrics=None):
        trainer = self.trainer
        if metric is None or not math.isfinite(float(metric)):
            raise ValueError("Cannot save a training checkpoint with a non-finite validation metric")
        improved = trainer.best_metric is None or metric < trainer.best_metric
        if improved:
            trainer.best_metric, trainer.best_epoch, trainer.bad_epochs = float(metric), epoch + 1, 0
        else:
            trainer.bad_epochs += 1
        self.best_metric, self.best_epoch = trainer.best_metric, trainer.best_epoch
        self._save(os.path.join(trainer.output_dir, "last.pth"), epoch, metric, train_metrics, val_metrics)
        if improved:
            self._save(os.path.join(trainer.output_dir, "best.pth"), epoch, metric, train_metrics, val_metrics)
        return self.best_metric, self.best_epoch

    def save_recovery(self, epoch, batch_idx=0):
        # Epoch-level resume: no misleading partially accumulated optimizer state.
        _logger.warning("Recovery during a batch is not supported; resume from last.pth")