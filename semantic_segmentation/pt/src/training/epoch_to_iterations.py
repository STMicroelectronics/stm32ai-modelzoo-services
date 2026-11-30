# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/


def normalize_training_schedule_from_epochs(cfg, train_loader):
    """
    Convert epoch-based training config into iteration-based runtime values.

    Expected config fields:
        cfg.training.epochs
        cfg.training.warmup_epochs
        cfg.training.print_interval          # already in iterations
        cfg.training.eval_interval           # in epochs
        cfg.training.checkpoint_interval     # in epochs

    Added runtime fields:
        cfg.training.iters_per_epoch
        cfg.training.max_iter
        cfg.training.warmup_iters
        cfg.training.eval_interval_iters
        cfg.training.checkpoint_interval_in_iterations
    """

    if not hasattr(train_loader, "__len__"):
        raise ValueError(
            "train_loader must support len() to convert epoch-based config to iterations."
        )

    iters_per_epoch = len(train_loader)
    if iters_per_epoch <= 0:
        raise ValueError("len(train_loader) must be > 0")

    cfg.training.iters_per_epoch = int(iters_per_epoch)

    # epochs -> max_iter
    if not hasattr(cfg.training, "epochs") or cfg.training.epochs is None:
        raise ValueError("cfg.training.epochs must be provided")

    cfg.training.max_iter = int(cfg.training.epochs * iters_per_epoch)

    # warmup_epochs -> warmup_iters
    warmup_epochs = getattr(cfg.training, "warmup_epochs", 0)
    cfg.training.warmup_iters = int(warmup_epochs * iters_per_epoch)

    # eval_interval (epochs) -> eval_interval_iters
    eval_interval = getattr(cfg.training, "eval_interval", None)
    if eval_interval is not None:
        cfg.training.eval_interval_iters = int(eval_interval * iters_per_epoch)
    else:
        cfg.training.eval_interval_iters = None

    # checkpoint_interval (epochs) -> checkpoint_interval_in_iterations
    checkpoint_interval = getattr(cfg.training, "checkpoint_interval", None)
    if checkpoint_interval is not None:
        cfg.training.checkpoint_interval_in_iterations = int(
            checkpoint_interval * iters_per_epoch
        )
    else:
        cfg.training.checkpoint_interval_in_iterations = None

    # sanity checks
    if cfg.training.max_iter <= 0:
        raise ValueError("cfg.training.max_iter must be > 0")

    if cfg.training.warmup_iters < 0:
        raise ValueError("cfg.training.warmup_iters must be >= 0")

    if (
        cfg.training.eval_interval_iters is not None
        and cfg.training.eval_interval_iters <= 0
    ):
        raise ValueError("cfg.training.eval_interval must be > 0 when provided")

    if (
        cfg.training.checkpoint_interval_in_iterations is not None
        and cfg.training.checkpoint_interval_in_iterations <= 0
    ):
        raise ValueError("cfg.training.checkpoint_interval must be > 0 when provided")

    if getattr(cfg.training, "print_interval", 0) <= 0:
        raise ValueError("cfg.training.print_interval must be > 0")

    return cfg