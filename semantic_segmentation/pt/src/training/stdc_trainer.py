# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
import os.path as osp
import time
import datetime
import logging

import torch
import torch.nn as nn
# import torch.distributed as dist

from semantic_segmentation.pt.src.utils.stdc_utils.loss import OhemCELoss
from semantic_segmentation.pt.src.utils.stdc_utils.detail_loss import DetailAggregateLoss
from semantic_segmentation.pt.src.utils.stdc_utils.optimizer_loss import Optimizer

from semantic_segmentation.pt.src.evaluation.stdc_evaluate import MscEvalV0
from common.onnx_utils.onnx_model_convertor import torch_model_export_static
from semantic_segmentation.pt.src.training.epoch_to_iterations import normalize_training_schedule_from_epochs

class STDCTrainer:

    def __init__(self, dataloaders, model, cfg):
        self.cfg = cfg
        self.train_loader = dataloaders["train"]
        self.val_loader = dataloaders["valid"]
        self.cfg = normalize_training_schedule_from_epochs(self.cfg, self.train_loader)
        self.net = model
        self.logger = logging.getLogger()
        self.rank = cfg.rank
        self.local_rank = cfg.local_rank
        self.distributed = cfg.distributed
        self.device = cfg.device

        self.max_miou = 0.0

        self._setup_model()
        self._setup_losses()
        self._setup_optimizer()
        self._setup_ddp()
        
        save_dir = osp.join(
        self.cfg.output_dir,
        self.cfg.general.saved_models_dir,
        )

        os.makedirs(save_dir, exist_ok=True)

        log_file = osp.join(save_dir, "training.log")

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)

        formatter = logging.Formatter(
            "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s"
        )

        file_handler.setFormatter(formatter)

        self.logger.addHandler(file_handler)
        if self.rank == 0:
            print("pretrained_weights:",self.cfg.model.model_path)

    def _setup_model(self):

        self.net.to(self.device)
        self.net.train()

    def _setup_losses(self):

        ignore_idx = self.train_loader.dataset.lb_ignore
        batch_size = self.cfg.training.batch_size
        crop_h, crop_w = self.cfg.model.input_shape[-2:]
        n_min = batch_size* crop_h* crop_w// 16
        
        self.criteria_p = OhemCELoss(thresh=0.7,n_min=n_min,ignore_lb=ignore_idx)
        self.criteria_16 = OhemCELoss(thresh=0.7,n_min=n_min,ignore_lb=ignore_idx)
        self.criteria_32 = OhemCELoss(thresh=0.7,n_min=n_min,ignore_lb=ignore_idx)
        
        self.boundary_loss_func = DetailAggregateLoss()

    def _setup_optimizer(self):

        opt_cfg = self.cfg.training.optimizer

        self.optim = Optimizer(
            #model=self.net, # check
            model=self._get_model(),
            loss=self.boundary_loss_func,
            lr0=opt_cfg.learning_rate,
            momentum=opt_cfg.momentum,
            wd=opt_cfg.weight_decay,
            warmup_steps=self.cfg.training.warmup_iters,
            warmup_start_lr=1e-5,
            max_iter=self.cfg.training.max_iter,
            power=self.cfg.training.scheduler.power,
        )

    def _setup_ddp(self):

        if not self.distributed:
            return

        self.net = nn.parallel.DistributedDataParallel(
            self.net,
            device_ids=[self.local_rank],
            output_device=self.local_rank,
            find_unused_parameters=True,
        )

    def _get_model(self):
        return (self.net.module if hasattr(self.net, "module") else self.net)

    def train(self):
        msg_iter = self.cfg.training.print_interval

        loss_avg = []
        loss_boundary_bce = []
        loss_boundary_dice = []

        st = time.time()
        glob_st = st

        diter = iter(self.train_loader)

        epoch = 0

        for it in range(self.cfg.training.max_iter):
            try:
                im, lb = next(diter)
            except StopIteration:
                epoch += 1
                if self.distributed and hasattr(self.train_loader.sampler, "set_epoch"):
                    self.train_loader.sampler.set_epoch(epoch)

                diter = iter(self.train_loader)
                im, lb = next(diter)

            im = im.to(self.device, non_blocking=True)
            lb = lb.to(self.device, non_blocking=True)

            lb = torch.squeeze(lb, 1) # check

            self.optim.zero_grad()
            outputs = self.net(im)

            use_b8 = True # hardcoded to always True to avoid extra config variable
            # getattr(
            #     self.cfg.model,
            #     "use_boundary_8",
            #     True,
            # ) 
            # getattr doesnt work to set something to usefull as it comes as None when its not set in the config. 
            # and its none, getattr doesnt change it to True or any other value

            if use_b8: # check
                out, out16, out32, detail8 = outputs
                boundary_bce_loss, boundary_dice_loss = self.boundary_loss_func(detail8,lb)
            else:
                out, out16, out32 = outputs
                boundary_bce_loss = 0.0
                boundary_dice_loss = 0.0

            lossp = self.criteria_p(out, lb)
            loss16 = self.criteria_16(out16, lb)
            loss32 = self.criteria_32(out32, lb)

            loss = (
                lossp
                + loss16
                + loss32
                + boundary_bce_loss
                + boundary_dice_loss
            )

            loss.backward()

            self.optim.step()

            loss_avg.append(loss.item())

            if use_b8:  # hardcoded to always True to avoid extra config variable
                loss_boundary_bce.append(
                    boundary_bce_loss.item()
                )
                loss_boundary_dice.append(
                    boundary_dice_loss.item()
                )

            if (it + 1) % msg_iter == 0:

                avg_loss = sum(loss_avg) / len(loss_avg)

                avg_bce = (
                    sum(loss_boundary_bce)
                    / max(
                        len(loss_boundary_bce),
                        1,
                    )
                )

                avg_dice = (
                    sum(loss_boundary_dice)
                    / max(
                        len(loss_boundary_dice),
                        1,
                    )
                )

                ed = time.time()

                eta = int(
                    (
                        self.cfg.training.max_iter
                        - it
                    )
                    * (
                        (ed - glob_st)
                        / max(it + 1, 1)
                    )
                )

                eta = str(
                    datetime.timedelta(
                        seconds=eta
                    )
                )

                if self.rank == 0:
                    self.logger.info(
                        f"it:{it+1}/"
                        f"{self.cfg.training.max_iter} "
                        f"lr:{self.optim.lr:.6f} "
                        f"loss:{avg_loss:.4f} "
                        f"boundary_bce:{avg_bce:.4f} "
                        f"boundary_dice:{avg_dice:.4f} "
                        f"eta:{eta}"
                    )

                loss_avg = []
                loss_boundary_bce = []
                loss_boundary_dice = []

                st = ed

            if ((it + 1)% self.cfg.training.checkpoint_interval_in_iterations== 0):
                self.evaluate_and_save(it + 1)

        self.finalize()
        # return onnx model after this
        onnx_model = None
        if self.distributed:
            if self.local_rank == 0:
                onnx_model = torch_model_export_static(cfg=self.cfg, 
                                         model_dir=self.cfg.output_dir, 
                                         model=self._get_model().to("cpu"))
        else: 
            onnx_model = torch_model_export_static(cfg=self.cfg, 
                                         model_dir=self.cfg.output_dir, 
                                         model=self._get_model().to("cpu"))   
        return onnx_model

    def evaluate_and_save(self, iteration):

        if self.rank == 0:
            self.logger.info(
                "Evaluating model..."
            )

        self.net.eval()

        with torch.no_grad():

            single_scale1 = MscEvalV0(scale=self.cfg.dataset.eval_scales[0])
            miou = single_scale1(self.net, self.val_loader, self.cfg.dataset.num_classes)

        if self.rank == 0:

            save_path = osp.join(self.cfg.output_dir,self.cfg.general.saved_models_dir,f"model_iter_{iteration}_miou_{miou:.4f}.pth",)

            torch.save(self._get_model().state_dict(),save_path)
            
            self.logger.info(f"mIoU={miou:.4f}")

            if miou > self.max_miou:
                self.max_miou = miou
                best_path = osp.join(self.cfg.output_dir,self.cfg.general.saved_models_dir,"model_best.pth",)
                torch.save(self._get_model().state_dict(),best_path)

        self.net.train()

    def finalize(self):

        if self.rank == 0:

            save_path = osp.join(
                self.cfg.output_dir,
                self.cfg.general.saved_models_dir,
                "model_final.pth",
            )

            torch.save(
                self._get_model().state_dict(),
                save_path,
            )