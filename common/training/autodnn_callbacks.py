# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import tensorflow as tf
from keras.src import backend
from common.training.lr_schedulers import generic_on_epoch_begin, _check_scheduler_arguments
from autodnn.autonnc.kladema.kladema_model import (
    get_scaled_kladema_loss,
    get_kladema_loss_info,
    _get_flattened_layers,
    get_layer_significance_scaling_factor,
    _get_kladema_loss_metrics,
)
from autodnn.utils.logger import logger

class KlademaTrainingLRScheduler(tf.keras.callbacks.Callback):
    """
    This callback implements a simple drop scheduler that maintains the initial
    learning rate for a specified number of epochs, and then drops it to a lower value
    for the remainder of training.
    
    The learning rate is updated at the beginning of each epoch.
    
    Arguments:
        initial_lr:
            A float, the initial learning rate.
        drop_lr:
            A float, the learning rate to use after the drop point.
        drop_epoch:
            An integer, the epoch number after which to drop the learning rate.
        verbose:
            A boolean. If set to `True`, the learning rate value is printed
            at the beginning of each epoch.
            
    Example usage:
        epochs = 100
        lr_scheduler = KlademaTrainingLRScheduler(
                            initial_lr=0.01,
                            drop_lr=0.001,
                            drop_epoch=50)
    """
    
    def __init__(self, initial_lr=None, drop_lr=None, drop_epoch=None, verbose=0):
        super().__init__()
        self.name = "KlademaTrainingLRScheduler"
        _check_scheduler_arguments(
                    [initial_lr, drop_lr, drop_epoch],
                    ["initial_lr", "drop_lr", "drop_epoch"],
                    self.name)
        self.initial_lr = initial_lr
        self.drop_lr = drop_lr
        self.drop_epoch = drop_epoch
        self.verbose = verbose
        
    def schedule(self, epoch, lr=None):
        if epoch < self.drop_epoch:
            return self.initial_lr
        else:
            return self.drop_lr
            
    def on_epoch_begin(self, epoch, logs=None):
        generic_on_epoch_begin(self, epoch, logs=None)
        
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        logs["lr"] = float(
            backend.convert_to_numpy(self.model.optimizer.learning_rate)
        )

class KlademaInfo(tf.keras.callbacks.Callback):
    """Utility callback to display kladema information."""
    def __init__(self, arch_loss_scaling_factor: float = 1e-2) -> None:
        super().__init__()
        self.arch_loss_scaling_factor = arch_loss_scaling_factor
    
    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        """Keras callback.

        Args:
            epoch : Epoch number
            logs : Logs
        """

        logger.info(f"Epoch: {epoch}")
        logger.info(f"Logs: {logs}")

        kladema_loss = get_scaled_kladema_loss(scaling_factor=self.arch_loss_scaling_factor)(self.model)
        logger.info(f"Kladema Regularization Loss: {kladema_loss}")
        train_loss = logs.get('loss') if logs else None
        logger.info(f"Epoch {epoch} Total Train Loss: {train_loss}")

        k_info = get_kladema_loss_info(self.model)
        logger.info(f"Kladema Layer wise k_Info: {k_info}")
        flattened_layers = _get_flattened_layers(self.model)
        layerwise_scaling_factors = get_layer_significance_scaling_factor(flattened_layers)
        logger.info(f'Kladema Layer wise scaling factors:\n{layerwise_scaling_factors}')
        layerwise_loss_info, _ = _get_kladema_loss_metrics(self.model)
        logger.info(f'Kladema Layer wise loss info:\n{layerwise_loss_info}')
    