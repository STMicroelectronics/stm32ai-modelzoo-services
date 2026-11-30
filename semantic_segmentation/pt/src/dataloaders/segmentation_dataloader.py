# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import torch
import torch.distributed as dist

from torch.utils.data import DataLoader
from semantic_segmentation.pt.src.datasets.dataset_factory import DATASET_FACTORY
from semantic_segmentation.pt.src.dataloaders.repeated_distributed_sampler import RepeatedDistSampler

def build_dataset(cfg, mode):
    dataset_name = cfg.dataset.dataset_name.lower()
    dataset_cls = DATASET_FACTORY[dataset_name]

    return dataset_cls(cfg=cfg,mode=mode)

def build_dataloader(cfg, mode):
    dataset = build_dataset(cfg, mode)
    is_train = mode == "train"
    batch_size = (
        cfg.training.batch_size
        if is_train
        else 1 #cfg.dataset.batch_size
    )

    drop_last = is_train
    if dist.is_initialized():

        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset,
            shuffle=is_train,
        )

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            drop_last=drop_last,
            num_workers=cfg.dataset.num_workers,
            pin_memory=True,
        )

    else:
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            drop_last=drop_last,
            num_workers=cfg.dataset.num_workers,
            pin_memory=True,
        )

    return dataloader

def build_dataloader_bisenet_old(cfg, mode):
    dataset = build_dataset(cfg, mode)
    is_train = mode == "train"
    batch_size = (
        cfg.training.batch_size
        if is_train
        else 1 #cfg.dataset.eval_batch_size
    )

    shuffle = is_train
    drop_last = is_train

    if dist.is_initialized():
        if is_train:
            n_train_images = (
                cfg.training.batch_size
                * dist.get_world_size()
                * cfg.training.max_iter
            )
            sampler = RepeatedDistSampler(
                dataset,
                n_train_images,
                shuffle=shuffle,
            )
        else:
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                shuffle=shuffle,
            )

        batch_sampler = torch.utils.data.BatchSampler(
            sampler,
            batch_size,
            drop_last=drop_last,
        )

        dataloader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=cfg.dataset.num_workers,
            pin_memory=True,
        )

    else:
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            num_workers=cfg.dataset.num_workers,
            pin_memory=True,
        )

    return dataloader


def build_train_dataloader(cfg):
    return build_dataloader(cfg, mode="train")


def build_validation_dataloader(cfg):
    return build_dataloader(cfg, mode="valid")


def build_test_dataloader(cfg):
    return build_dataloader(cfg, mode="test")


def build_quantization_dataloader(cfg):
    return build_dataloader(cfg, mode="quantization")


def build_prediction_dataloader(cfg):
    return build_dataloader(cfg, mode="predict")