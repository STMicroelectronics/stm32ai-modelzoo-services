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
import logging

from tabulate import tabulate

import torch
import torch.nn as nn
# import torch.distributed as dist
import torch.cuda.amp as amp

from semantic_segmentation.pt.src.evaluation.bisenet_evaluate import eval_model
from common.training.lr_schedulers import WarmupPolyLrScheduler
from semantic_segmentation.pt.src.utils.bisenet_utils.ohem_ce_loss import OhemCELoss
from semantic_segmentation.pt.src.utils.bisenet_utils.meters import TimeMeter, AvgMeter
from semantic_segmentation.pt.src.utils.bisenet_utils.logger import log_msg
from common.onnx_utils.onnx_model_convertor import torch_model_export_static
from semantic_segmentation.pt.src.training.epoch_to_iterations import normalize_training_schedule_from_epochs

class BisenetTrainer:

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

        self.criteria_pre = None
        self.criteria_aux = None

        self.optim = None
        self.scaler = None
        self.lr_scheduler = None

        self.time_meter = None
        self.loss_meter = None
        self.loss_pre_meter = None
        self.loss_aux_meters = None

        self._setup() 

    def _setup(self):

        self._setup_model()
        self._setup_optimizer()
        self._setup_amp()
        self._setup_ddp()
        self._setup_meters()
        self._setup_scheduler()

    def _setup_model(self):
        lb_ignore = self.train_loader.dataset.lb_ignore
        if self.cfg.model.use_sync_bn:
            self.net = nn.SyncBatchNorm.convert_sync_batchnorm(self.net)

        self.net.to(self.cfg.device)
        self.net.train()
        self.criteria_pre = OhemCELoss(0.7, lb_ignore)
        self.criteria_aux = [
            OhemCELoss(0.7, lb_ignore)
            #for _ in range(self.cfg.model.num_aux_heads)
            for _ in range(4) # model has fixed 4 heads
        ]

    def _setup_optimizer(self):
        model = self.net
        if hasattr(model, "get_params"):
            (
                wd_params,
                nowd_params,
                lr_mul_wd_params,
                lr_mul_nowd_params
            ) = model.get_params()

            wd_val = 0
            params_list = [
                {"params": wd_params},
                {
                    "params": nowd_params,
                    "weight_decay": wd_val
                },
                {
                    "params": lr_mul_wd_params,
                    "lr": self.cfg.training.optimizer.SGD.learning_rate * 10
                },
                {
                    "params": lr_mul_nowd_params,
                    "weight_decay": wd_val,
                    "lr": self.cfg.training.optimizer.SGD.learning_rate * 10
                },
            ]
        else:
            wd_params = []
            non_wd_params = []

            for name, param in model.named_parameters():
                if param.dim() == 1:
                    non_wd_params.append(param)
                elif param.dim() in [2, 4]:
                    wd_params.append(param)

            params_list = [
                {"params": wd_params},
                {
                    "params": non_wd_params,
                    "weight_decay": 0
                },
            ]

        self.optim = torch.optim.SGD(
            params_list,
            lr=self.cfg.training.optimizer.SGD.learning_rate,
            momentum=self.cfg.training.optimizer.SGD.momentum,
            weight_decay=self.cfg.training.optimizer.SGD.weight_decay,
        )

    def _setup_amp(self):
        self.scaler = amp.GradScaler()


    def _setup_ddp(self):
        if not self.distributed:
            return

        self.net = nn.parallel.DistributedDataParallel(
            self.net,
            device_ids=[self.local_rank],
            output_device=self.local_rank,
        )

    def _setup_meters(self):
        self.time_meter = TimeMeter(self.cfg.training.max_iter)
        self.loss_meter = AvgMeter("loss")
        self.loss_pre_meter = AvgMeter("loss_pre")
        self.loss_aux_meters = [
            AvgMeter(f"loss_aux{i}")
            #for i in range(self.cfg.model.num_aux_heads)
            for i in range(4) # model has fixed 4 heads
        ]

    def _setup_scheduler(self):
        sched_cfg = self.cfg.training.scheduler
        self.lr_scheduler = WarmupPolyLrScheduler(
            self.optim,
            power=sched_cfg.power,
            max_iter=self.cfg.training.max_iter,
            warmup_iter=self.cfg.training.warmup_iters,
            warmup_ratio=sched_cfg.warmup_ratio,
            warmup=sched_cfg.warmup,
        )

    def train(self):
        self.logger.info("Starting training")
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

            im = im.to(self.cfg.device, non_blocking=True)
            lb = lb.to(self.cfg.device, non_blocking=True)
            # im = im.cuda(non_blocking=True)
            # lb = lb.cuda(non_blocking=True)
            lb = torch.squeeze(lb, 1)
            self.optim.zero_grad()

            #with amp.autocast(enabled=self.cfg.training.fp16):
            with amp.autocast(enabled=True):
                logits, *logits_aux = self.net(im)
                loss_pre = self.criteria_pre(logits, lb)
                loss_aux = [
                    crit(lgt, lb)
                    for crit, lgt in zip(self.criteria_aux, logits_aux)
                ]
                loss = loss_pre + sum(loss_aux)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optim)
            self.scaler.update()
            torch.cuda.synchronize()
            self.time_meter.update()
            self.loss_meter.update(loss.item())
            self.loss_pre_meter.update(loss_pre.item())

            _ = [
                meter.update(lss.item())
                for meter, lss in zip(self.loss_aux_meters, loss_aux)
            ]

            if (it + 1) % self.cfg.training.print_interval == 0:
                lr = self.lr_scheduler.get_lr()
                lr = sum(lr) / len(lr)
                msg = log_msg(
                    it,
                    self.cfg.training.max_iter,
                    lr,
                    self.time_meter,
                    self.loss_meter,
                    self.loss_pre_meter,
                    self.loss_aux_meters
                )

                if self.rank == 0 and (it + 1) % self.cfg.training.print_interval == 0:
                    self.logger.info(msg)

            if ((it + 1) % self.cfg.training.checkpoint_interval_in_iterations== 0):
                if self.rank == 0:
                    save_pth = osp.join(
                        os.path.join(self.cfg.output_dir, self.cfg.general.saved_models_dir),
                        f"model_iter_{it + 1}.pth"
                    )

                    self.logger.info(
                        f"\n[Checkpoint] Saving model to {save_pth}"
                    )

                    #model_to_save = (self.net.module if hasattr(self.net, "module") else self.net)
                    torch.save(self._get_model().state_dict(), save_pth,)

            self.lr_scheduler.step()
        self._finalize_training()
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

    def _get_model(self):
        return self.net.module if hasattr(self.net, "module") else self.net

    def _finalize_training(self):
        save_pth = osp.join(os.path.join(self.cfg.output_dir, self.cfg.general.saved_models_dir), "model_final.pth")
        self.logger.info(f"\nsave models to {save_pth}")

       #state = self.net.module.state_dict()

        if self.rank == 0:
            torch.save(self._get_model().state_dict(), save_pth,)

        self.logger.info("\nevaluating the final model")

        torch.cuda.empty_cache()

        iou_heads, iou_content, f1_heads, f1_content = eval_model(
            self.cfg,
            self._get_model(),
            self.val_loader
        )

        self.logger.info(
            '\neval results of f1 score metric:'
        )

        self.logger.info(
            '\n' + tabulate(
                f1_content,
                headers=f1_heads,
                tablefmt='orgtbl'
            )
        )

        self.logger.info(
            '\neval results of miou metric:'
        )

        self.logger.info(
            '\n' + tabulate(
                iou_content,
                headers=iou_heads,
                tablefmt='orgtbl'
            )
        )