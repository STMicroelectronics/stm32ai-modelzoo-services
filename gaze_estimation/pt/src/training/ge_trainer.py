# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import copy
import logging
import os
import random
from collections import OrderedDict
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import yaml
from omegaconf import DictConfig, OmegaConf
from timm import utils
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from common.onnx_utils.onnx_model_convertor import torch_model_export_static
from common.utils import flatten_config
from gaze_estimation.pt.src.evaluation.utils import save_predictions_csv
from gaze_estimation.pt.src.training.loss import AverageMeter, GazeRegressionLoss, GECheckpointSaver
from gaze_estimation.pt.src.utils.metrics import angular_error_deg
from gaze_estimation.pt.wrappers.models.utils import _extract_state_dict, normalize_state_dict


_logger = logging.getLogger("train")


class GETrainer:
    """
    Gaze Estimation Trainer.

    This class encapsulates the training and validation logic for gaze
    estimation models. It handles model initialization, data loading,
    training loop management, evaluation, and logging based on a provided
    configuration.

    Attributes:
        args (Namespace or dict): Configuration object containing training
            hyperparameters such as learning rate, number of epochs, optimizer
            type, checkpoint paths, logging options, and device selection.
        model (torch.nn.Module): The neural network model to train and evaluate.
        dataloaders (dict): A dictionary containing 'train' and 'val'
            DataLoader objects for iterating over the dataset splits.

    Typical usage example:
        trainer = GETrainer(args, model, dataloaders)
        trainer.train()
        trainer.evaluate()
    """

    def __init__(self, cfg, model, dataloaders):
        self.cfg = cfg
        self.config_dict = OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else (
            cfg.toDict() if hasattr(cfg, "toDict") else dict(cfg)
        )
        self.args = SimpleNamespace(**flatten_config(cfg, preserve_keys=("degradation",)))
        self.args.input_size = self.args.input_shape
        self.model = model
        self.dataloaders = dataloaders
        self.device = None
        self.use_amp = False
        self.amp_dtype = torch.float16
        self.amp_autocast = nullcontext
        self.loss_scaler = None
        self.optimizer = self.model_ema = None
        self.loader_train = self.loader_eval = self.dataset_train = None
        self.train_loss_fn = self.validate_loss_fn = None
        self.saver = self.writer = None
        self.output_dir = os.path.join(self.args.output_dir, self.args.saved_models_dir)
        self.lr_scheduler = self.num_epochs = None
        self.start_epoch = 0
        self.resume_epoch = None
        self.best_metric = self.best_epoch = None
        self.bad_epochs = 0
        self.resume_checkpoint = None
        self.best_state_dict = None
        self.best_checkpoint = None

    def _unwrap_model(self):
        return self.model.module if hasattr(self.model, "module") else self.model

    def train(self):
        self.setup_environment()
        self.process_model()
        self.create_optimizer()
        self.setup_amp_and_scaler()
        self.resume_if_needed()
        self.setup_model_ema()
        self.setup_distributed_and_compile()
        self.process_dataloaders()
        self.setup_losses()
        self.setup_lr_scheduler_and_start()
        self.setup_checkpoint_and_logging()
        try:
            self.train_loop()
        finally:
            if self.writer is not None:
                self.writer.close()
        if self.args.distributed and self.args.rank != 0:
            return None
        model = self._unwrap_model()
        best_path = os.path.join(self.output_dir, "best.pth")
        if os.path.isfile(best_path):
            best = torch.load(best_path, map_location="cpu", weights_only=False)
            model.load_state_dict(normalize_state_dict(_extract_state_dict(best)), strict=True)
        elif self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict, strict=True)
        return torch_model_export_static(cfg=self.cfg, model_dir=self.output_dir, model=model.to("cpu"))

    def _as_torch_device(self, device):
        return torch.device(device) if isinstance(device, str) else device

    def setup_environment(self):
        if not logging.getLogger().handlers:
            utils.setup_default_logging()
        args = self.args
        args.distributed = getattr(args, "distributed", False)
        args.rank = getattr(args, "rank", 0)
        args.local_rank = getattr(args, "local_rank", 0)
        args.world_size = getattr(args, "world_size", 1)
        args.grad_accum_steps = getattr(args, "grad_accum_steps", 1)
        self.device = torch.device(getattr(args, "device", "cuda" if torch.cuda.is_available() else "cpu"))
        seed = getattr(args, "seed", 42)
        seed = 42 if seed is None else seed
        if not getattr(args, "seed_initialized", False):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        self.use_amp = bool(getattr(args, "amp", False)) and self.device.type == "cuda"
        if self.use_amp and getattr(args, "amp_impl", "native") != "native":
            raise ValueError("Deployment training uses native torch.amp, not Apex")
        if getattr(args, "grad_accum_steps", 1) != 1:
            raise ValueError("Deployment-script parity requires grad_accum_steps: 1")
        _logger.info("Training on %s; seed=%s", self.device, seed)

    def process_model(self):
        if not isinstance(self.model, nn.Module):
            raise TypeError("GETrainer requires a trainable PyTorch model")
        self.model.to(self.device)
        if getattr(self.args, "channels_last", False):
            self.model.to(memory_format=torch.channels_last)
        if self.args.distributed and getattr(self.args, "sync_bn", False):
            self.model = nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
        self.data_config = {"input_size": self.args.input_shape}

    def create_optimizer(self):
        options = self.cfg.training.optimizer
        lr = options.lr if options.lr is not None else self.cfg.training.lr_scheduler.lr
        if lr is None:
            lr = self.cfg.training.lr_scheduler.lr_base
        lr = 1e-4 if lr is None else lr
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr,
            weight_decay=options.weight_decay if options.weight_decay is not None else 1e-4,
            betas=tuple(options.betas or options.get("opt-betas") or (0.9, 0.999)),
            eps=options.eps or options.get("opt-eps") or 1e-8,
        )

    def setup_amp_and_scaler(self):
        self.amp_autocast = lambda: torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp)
        self.loss_scaler = torch.amp.GradScaler(self.device.type, enabled=self.use_amp)

    def resume_if_needed(self):
        path = getattr(self.args, "resume_training_from", None)
        if not path:
            return
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(normalize_state_dict(_extract_state_dict(checkpoint)), strict=True)
        optimizer_state = checkpoint.get("optimizer_state_dict", checkpoint.get("optimizer"))
        if optimizer_state is None or "epoch" not in checkpoint:
            raise ValueError("Resume requires model, optimizer and epoch state; use model_path for weights-only initialization")
        self.optimizer.load_state_dict(optimizer_state)
        scaler_state = checkpoint.get("scaler_state_dict")
        if scaler_state is not None:
            self.loss_scaler.load_state_dict(scaler_state)
        # timm v2 checkpoints store the completed zero-based epoch; deployment
        # and service v3 checkpoints store a completed one-based epoch.
        self.resume_epoch = checkpoint.get("next_epoch", checkpoint["epoch"] + (1 if checkpoint.get("version") == 2 else 0))
        self.best_metric = checkpoint.get("best_error", checkpoint.get("metric"))
        if self.best_metric is None and checkpoint.get("val_metrics"):
            self.best_metric = checkpoint["val_metrics"].get("angular", checkpoint["val_metrics"].get("ang"))
        self.best_epoch = checkpoint.get("best_epoch", checkpoint["epoch"])
        self.bad_epochs = checkpoint.get("bad_epochs", 0)
        self.resume_checkpoint = checkpoint
        saved_config = checkpoint.get("config", {})
        saved_training = saved_config.get("training", {}) if isinstance(saved_config, dict) else {}
        if saved_training:
            # Existing checkpoints predate the geodesic-weight naming change.
            saved_training = dict(saved_training)
            if "lambda_geo" not in saved_training and "lambda_gt" in saved_training:
                saved_training["lambda_geo"] = saved_training["lambda_gt"]
            for name in ("lambda_geo", "lambda_smooth", "smooth_beta", "freeze_bn_stats"):
                if name in saved_training and saved_training[name] != self.cfg.training[name]:
                    raise ValueError(f"Resume training.{name} differs from the saved checkpoint")
        best_path = os.path.join(os.path.dirname(os.path.abspath(path)), "best.pth")
        if not os.path.isfile(best_path):
            best_path = os.path.join(os.path.dirname(os.path.abspath(path)), "model_best.pth.tar")
        if os.path.isfile(best_path):
            best = torch.load(best_path, map_location="cpu", weights_only=False)
            self.best_checkpoint = best
            self.best_state_dict = normalize_state_dict(_extract_state_dict(best))
            best_error = best.get("best_error", best.get("metric"))
            if best_error is None and best.get("val_metrics"):
                best_error = best["val_metrics"].get("angular", best["val_metrics"].get("ang"))
            if best_error is not None:
                self.best_metric = best_error
                self.best_epoch = best.get("best_epoch", best.get("epoch"))
        else:
            self.best_checkpoint = copy.deepcopy(checkpoint)
            self.best_state_dict = copy.deepcopy(self.model.state_dict())
        _logger.info("Resuming after epoch %s from %s", self.resume_epoch, path)

    def setup_model_ema(self):
        if getattr(self.args, "model_ema", False):
            raise ValueError("Deployment-script parity does not use model EMA")
        self.model_ema = None

    def setup_distributed_and_compile(self):
        if self.args.distributed:
            self.model = DistributedDataParallel(
                self.model,
                device_ids=[self.device.index] if self.device.type == "cuda" else None,
                broadcast_buffers=not getattr(self.args, "no_ddp_bb", False),
            )

    def process_dataloaders(self):
        self.loader_train = self.dataloaders.get("train")
        self.loader_eval = self.dataloaders.get("valid")
        if self.loader_train is None or self.loader_eval is None or not len(self.loader_train) or not len(self.loader_eval):
            raise ValueError("Training requires nonempty labeled train and validation dataloaders")
        self.dataset_train = self.loader_train.dataset

    def setup_losses(self):
        args = self.args
        self.train_loss_fn = GazeRegressionLoss(
            getattr(args, "lambda_geo", 1.0), getattr(args, "lambda_smooth", 0.1),
            getattr(args, "smooth_beta", 0.1),
        ).to(self.device)
        self.validate_loss_fn = self.train_loss_fn

    def setup_checkpoint_and_logging(self):
        if self.args.rank != 0:
            return
        os.makedirs(self.output_dir, exist_ok=True)
        self.saver = GECheckpointSaver(self)
        if self.best_state_dict is not None:
            # Preserve the prior best model when resuming into a new Hydra run.
            torch.save(self.best_checkpoint, os.path.join(self.output_dir, "best.pth"))
        with open(os.path.join(self.output_dir, "args.yaml"), "w", encoding="utf-8") as stream:
            yaml.safe_dump(self.config_dict, stream)
        if getattr(self.args, "log_tb", False):
            self.writer = SummaryWriter(log_dir=self.output_dir)

    def setup_lr_scheduler_and_start(self):
        self.num_epochs = self.cfg.training.epochs
        options = self.cfg.training.lr_scheduler
        self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=options.T_max or self.num_epochs,
            eta_min=options.eta_min if options.eta_min is not None else 0.0,
        )
        self.start_epoch = self.resume_epoch if self.resume_epoch is not None else 0
        if self.resume_checkpoint is not None:
            state = self.resume_checkpoint.get("scheduler_state_dict", self.resume_checkpoint.get("scheduler"))
            if state is not None:
                self.lr_scheduler.load_state_dict(state)
            else:
                _logger.warning("Legacy checkpoint has no scheduler state; reconstructing cosine epoch position")
                self.lr_scheduler.last_epoch = self.start_epoch
                self.lr_scheduler._last_lr = [group["lr"] for group in self.optimizer.param_groups]
            self._restore_rng_state(self.resume_checkpoint.get("rng_state"))
        if self.start_epoch >= self.num_epochs:
            raise ValueError("training.epochs must exceed the completed epoch in the resume checkpoint")

    def _batch(self, batch, device):
        if isinstance(batch, dict):
            images = batch.get("image")
            target = batch.get("gaze")
        else:
            images, target = batch[0], batch[-1]
        if images is None or target is None:
            raise ValueError(
                "Gaze training batches must contain images and face_gaze labels"
            )
        return images.to(device, non_blocking=True), target.to(device, non_blocking=True)

    def _run_epoch(self, model, loader, loss_fn, device, training, optimizer=None,
                   amp_autocast=None):
        model.train(training)
        if training and getattr(self.args, "freeze_bn_stats", False):
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        meters = {name: AverageMeter() for name in ("loss", "geo", "smooth", "ang")}
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for batch_index, batch in enumerate(loader):
                images, target = self._batch(batch, device)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                with (amp_autocast or self.amp_autocast)():
                    output = model(images)
                    if isinstance(output, (tuple, list)):
                        output = output[0]
                    total, loss_geo, loss_smooth = loss_fn.components(output, target)
                if not torch.isfinite(total).item():
                    raise FloatingPointError(f"Non-finite gaze {'training' if training else 'validation'} loss at batch {batch_index}")
                if training:
                    self.loss_scaler.scale(total).backward()
                    clip = getattr(self.args, "grad_clip_norm", 1.0)
                    if clip > 0:
                        self.loss_scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), clip)
                    self.loss_scaler.step(optimizer)
                    self.loss_scaler.update()
                values = {"loss": total.item(), "geo": loss_geo.item(), "smooth": loss_smooth.item(),
                          "ang": angular_error_deg(output.detach(), target).item()}
                for name, value in values.items():
                    meters[name].update(value, len(target))
                if getattr(self.args, "dryrun", False):
                    break
        if not meters["loss"].count:
            raise ValueError("The training/validation dataloader produced no samples")
        result = OrderedDict((name, meter.avg) for name, meter in meters.items())
        if self.args.distributed:
            totals = torch.tensor([*(meter.sum for meter in meters.values()), meters["loss"].count],
                                  dtype=torch.float64, device=device)
            torch.distributed.all_reduce(totals)
            result = OrderedDict((name, float(totals[index] / totals[-1])) for index, name in enumerate(meters))
        return result

    def train_one_epoch(self, epoch, model, loader, optimizer, loss_fn, args=None,
                        device=None, lr_scheduler=None, saver=None, output_dir=None,
                        amp_autocast=None, loss_scaler=None, model_ema=None):
        return self._run_epoch(model, loader, loss_fn, self._as_torch_device(device or self.device),
                               True, optimizer, amp_autocast)

    def validate(self, model, loader, loss_fn, args=None, device=None,
                 amp_autocast=None, log_suffix=""):
        return self._run_epoch(model, loader, loss_fn, self._as_torch_device(device or self.device),
                               False, amp_autocast=amp_autocast)

    def train_loop(self):
        patience = getattr(self.args, "early_stopping_patience", 8)
        for epoch in range(self.start_epoch, self.num_epochs):
            if self.args.distributed and hasattr(self.loader_train.sampler, "set_epoch"):
                self.loader_train.sampler.set_epoch(epoch)
            train_metrics = self.train_one_epoch(epoch, self.model, self.loader_train, self.optimizer, self.train_loss_fn)
            eval_metrics = self.validate(self.model, self.loader_eval, self.validate_loss_fn)
            self.lr_scheduler.step()  # Same timing as the deployment script.
            if self.args.rank == 0:
                summary_path = os.path.join(self.output_dir, "summary.csv")
                utils.update_summary(epoch + 1, train_metrics, eval_metrics,
                                     filename=summary_path,
                                     lr=self.optimizer.param_groups[0]["lr"],
                                     write_header=not os.path.isfile(summary_path) or os.path.getsize(summary_path) == 0)
                if self.writer is not None:
                    for prefix, metrics in (("train", train_metrics), ("eval", eval_metrics)):
                        for name, value in metrics.items():
                            self.writer.add_scalar(f"{prefix}/{name}", value, epoch + 1)
                self.saver.save_checkpoint(epoch, metric=eval_metrics["ang"],
                                           train_metrics=train_metrics, val_metrics=eval_metrics)
                _logger.info("Epoch %s/%s | train=%.3f deg | val=%.3f deg | loss=%.5f",
                             epoch + 1, self.num_epochs, train_metrics["ang"], eval_metrics["ang"], eval_metrics["loss"])
            stop = self.bad_epochs >= patience
            if self.args.distributed:
                stop_tensor = torch.tensor(int(stop), device=self.device)
                torch.distributed.broadcast(stop_tensor, src=0)
                stop = bool(stop_tensor.item())
            if stop or getattr(self.args, "dryrun", False):
                break

    @staticmethod
    def _rng_state():
        return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

    @staticmethod
    def _restore_rng_state(state):
        if state is None:
            return
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"].cpu())
        if torch.cuda.is_available() and state.get("cuda") is not None:
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])

    @torch.no_grad()
    def predict_to_csv(self, model, loader, device, out_csv):
        model.eval()
        rows = []
        for batch in loader:
            images, _ = self._batch(batch, device)
            predictions = model(images).cpu().numpy()
            if isinstance(batch, dict) and "subject" in batch:
                for index, subject in enumerate(batch["subject"]):
                    rows.append({"subject": subject, "frame_index": int(batch["frame_index"][index]),
                                 "cam_index": int(batch["cam_index"][index]),
                                 "pred_pitch": float(predictions[index, 0]), "pred_yaw": float(predictions[index, 1])})
        save_predictions_csv(rows, out_csv)