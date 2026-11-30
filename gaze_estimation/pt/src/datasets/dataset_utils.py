# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from functools import partial

import torch
from timm.data.dataset import IterableImageDataset
from timm.data.distributed_sampler import OrderedDistributedSampler
from timm.data.loader import MultiEpochsDataLoader, _worker_init


def _image_input_shape(input_shape):
    """Return an unbatched CHW model input shape."""
    input_shape = tuple(input_shape)
    if len(input_shape) == 4:
        input_shape = input_shape[1:]
    if len(input_shape) != 3:
        raise ValueError(
            "Expected model input_shape to be (C, H, W) or (N, C, H, W), "
            f"got {input_shape}"
        )
    if input_shape[0] not in (1, 3, 4):
        raise ValueError(f"Expected a channel-first input shape, got {input_shape}")
    if any(not isinstance(dimension, int) or dimension <= 0 for dimension in input_shape):
        raise ValueError(f"Image dimensions must be positive integers, got {input_shape}")
    return input_shape


def create_loader(
    dataset,
    batch_size,
    is_training=False,
    num_workers=1,
    distributed=False,
    pin_memory=False,
    use_multi_epochs_loader=False,
    persistent_workers=True,
    worker_seeding="all",
):
    if isinstance(dataset, IterableImageDataset):
        dataset.set_loader_cfg(num_workers=num_workers)

    sampler = None
    if distributed and not isinstance(dataset, torch.utils.data.IterableDataset):
        if is_training:
            sampler = torch.utils.data.distributed.DistributedSampler(dataset)
        else:
            sampler = OrderedDistributedSampler(dataset)

    loader_class = torch.utils.data.DataLoader
    if use_multi_epochs_loader:
        loader_class = MultiEpochsDataLoader

    loader_args = {
        "batch_size": batch_size,
        "shuffle": not isinstance(dataset, torch.utils.data.IterableDataset)
        and sampler is None
        and is_training,
        "num_workers": num_workers,
        "sampler": sampler,
        "pin_memory": pin_memory,
        "drop_last": is_training,
        "worker_init_fn": partial(_worker_init, worker_seeding=worker_seeding),
        "persistent_workers": persistent_workers and num_workers > 0,
    }

    try:
        loader = loader_class(dataset, **loader_args)
    except TypeError:
        loader_args.pop("persistent_workers")
        loader = loader_class(dataset, **loader_args)

    return loader


def prepare_kwargs_for_dataloader(cfg):
    from types import SimpleNamespace

    from common.utils import flatten_config

    args_raw = flatten_config(cfg)
    if isinstance(args_raw, dict):
        args = SimpleNamespace(**args_raw)
    else:
        args = args_raw

    if not hasattr(args, "batch_size") or args.batch_size is None:
        args.batch_size = 128
    if not hasattr(args, "validation_batch_size") or args.validation_batch_size is None:
        args.validation_batch_size = args.batch_size
    batch_size = getattr(args, "batch_size", 128)
    quantization_split = getattr(args, "quantization_split", None)
    seed = getattr(args, "seed", None)

    return {
        "img_size": _image_input_shape(args.input_shape),
        "batch_size": batch_size,
        "test_batch_size": getattr(args, "validation_batch_size", batch_size),
        "distributed": getattr(args, "distributed", False),
        "mean": getattr(args, "mean", None),
        "std": getattr(args, "std", None),
        "num_workers": getattr(args, "workers", 4),
        "pin_memory": getattr(args, "pin_mem", False),
        "use_multi_epochs_loader": getattr(args, "use_multi_epochs_loader", False),
        "worker_seeding": getattr(args, "worker_seeding", "all"),
        "test_path": getattr(args, "test_path", None),
        "train_split": getattr(args, "train_split", None) or "train",
        "val_split": getattr(args, "val_split", None) or "val",
        "test_split": getattr(args, "test_split", None) or "test",
        "prediction_path": getattr(args, "prediction_path", None),
        "quantization_path": getattr(args, "quantization_path", None),
        "quantization_max_samples": getattr(args, "quantization_max_samples", None),
        "quantization_split": quantization_split if quantization_split is not None else 0.1,
        "seed": seed if seed is not None else 123,
        "use_head_pose": getattr(args, "use_head_pose", False),
        "augmentation_mode": getattr(args, "augmentation_mode", "none"),
        "color_jitter": getattr(args, "color_jitter", 0.0),
        "blur_prob": getattr(args, "blur_prob", 0.0),
    }