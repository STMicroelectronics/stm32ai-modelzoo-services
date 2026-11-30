# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os

from munch import DefaultMunch
import tensorflow as tf

# Suppress TensorFlow warnings to reduce log clutter
import logging
logging.getLogger('mlflow.tensorflow').setLevel(logging.ERROR)
logging.getLogger('tensorflow').setLevel(logging.ERROR)

# Import utility functions and modules
from common.utils import (
    log_to_file, model_summary
)
from common.training import (
    get_optimizer
)
from image_classification.tf.src.utils import get_loss, change_model_number_of_classes, change_model_input_shape
from image_classification.tf.src.data_augmentation import DataAugmentationLayer
from image_classification.tf.src.training.ic_trainer import _add_preprocessing_layers, MultiResCallback, _get_callbacks, ICTrainer


@tf.keras.utils.register_keras_serializable()
class AutoDNNICModelWrapper(tf.keras.Model):
    """
    Custom Keras Model wrapper that supports additional loss functions.
    This wrapper allows adding custom losses (like Kladema loss) during training.
    """

    def __init__(self, *args, **kwargs):
        super(AutoDNNICModelWrapper, self).__init__(*args, **kwargs)
        self.autodnn_loss = None

    def set_additional_loss_fn(self, autodnn_loss):
        """Set an additional loss function to be used during training."""
        self.autodnn_loss = autodnn_loss

    def train_step(self, data):
        """Custom training step that incorporates additional loss."""
        x, y = data

        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            loss = self.compute_loss(x, y, y_pred)
            
            # Add additional loss if it exists
            if self.autodnn_loss is not None:
                loss += self.autodnn_loss(self)

        # Compute gradients
        trainable_vars = self.trainable_variables
        gradients = tape.gradient(loss, trainable_vars)

        # Update weights
        self.optimizer.apply(gradients, trainable_vars)

        # Update metrics (includes the metric that tracks the loss)
        for metric in self.metrics:
            if metric.name == "loss":
                metric.update_state(loss)
            else:
                metric.update_state(y, y_pred)

        # Return a dict mapping metric names to current value
        return {m.name: m.result() for m in self.metrics}
    
    def calculate_gradients(self, data_loader, num_stop=10000) -> list:
        """Calculate accumulated gradients over a specified number of samples.
        
        Args:
            data_loader: tf.data.Dataset or Iterator providing batches of (x, y) data
            num_stop (int): Maximum number of samples to process
        
        Returns:
            list: Accumulated and averaged gradients for each trainable weight
        """
        accumulated_gradients = [tf.zeros_like(weight) for weight in self.trainable_weights]
        num_data = 0
        
        for x, y in data_loader:
            batch_size = x.shape[0]
            if num_data + batch_size > num_stop:
                break
                
            with tf.GradientTape() as tape:
                y_pred = self(x, training=False)
                loss = self.compiled_loss(y, y_pred)
                
                if self.autodnn_loss is not None:
                    loss += self.autodnn_loss(self)
            
            gradients = tape.gradient(loss, self.trainable_weights)
            
            for i, gradient in enumerate(gradients):
                if gradient is not None:
                    accumulated_gradients[i] += gradient * batch_size
            
            num_data += batch_size
        
        # Normalize gradients by number of samples
        accumulated_gradients = [accumulated_gradient / num_data for accumulated_gradient in accumulated_gradients]
        return accumulated_gradients

def _enhance_model_with_AutoDNNICModelWrapper(model: tf.keras.Model) -> AutoDNNICModelWrapper:
    """
    Wraps a given Keras model with the STICModelWrapper to enable support for additional losses.

    Args:
        model (tf.keras.Model): The base Keras model to wrap.
        additional_loss (callable, optional): An additional loss function to be used during training.

    Returns:
        AutoDNNICModelWrapper: The wrapped model.
    """
    inputs = tf.keras.Input(shape=model.input_shape[1:])
    outputs = model(inputs)
    return AutoDNNICModelWrapper(inputs=inputs, outputs=outputs)

def _extract_model_from_AutoDNNICModelWrapper(wrapper_model: AutoDNNICModelWrapper) -> tf.keras.Model:
    """
    Extracts the original Keras model from the AutoDNNICModelWrapper.

    Args:
        wrapper_model (AutoDNNICModelWrapper): The wrapped model containing the original model.
    Returns:
        tf.keras.Model: The original Keras model extracted from the wrapper.
    """
    return wrapper_model.layers[-1]

# Main class for training image classification models
class AutoDNNICTrainer(ICTrainer):
    def __init__(self, cfg, model=None, dataloaders=None, additional_loss=None):
        """
        Initializes the trainer with configuration, model, and datasets.

        Args:
            cfg: Configuration object.
            model: TensorFlow model.
            dataloaders: Dictionary containing training, validation, and test datasets.
            additional_loss: Optional additional loss function (e.g., Kladema loss).
        """
        super().__init__(cfg, model, dataloaders)
        self.additional_loss = additional_loss

    def prepare(self):
        """
        Prepares the model, datasets, and callbacks for training.
        """
        # Print dataset statistics
        print("Dataset stats:")
        train_size = sum([x.shape[0] for x, _ in self.train_ds])
        valid_size = sum([x.shape[0] for x, _ in self.valid_ds])
        if self.test_ds:
            test_size = sum([x.shape[0] for x, _ in self.test_ds])

        print("  classes:", self.num_classes)
        print("  training set size:", train_size)
        print("  validation set size:", valid_size)
        if self.test_ds:
            print("  test set size:", test_size)
        else:
            print("  no test set")

        # Log dataset information
        if self.cfg.dataset.dataset_name:
            log_to_file(self.output_dir, f"Dataset : {self.cfg.dataset.dataset_name}")

        # Prepare the model
        cfm = self.cfg.model
        if cfm.model_path:
            self.model = change_model_number_of_classes(self.model, self.num_classes)
            print(f"[INFO] : Initialized model with weights from model file {cfm.model_path}")
            log_to_file(self.cfg.output_dir, (f"Weights from model file : {cfm.model_path}"))
        elif cfm.model_name:
            print(f"[INFO] : Using `{cfm.model_name}` model")
            log_to_file(self.cfg.output_dir, (f"Model name : {cfm.model_name}"))

        # Add preprocessing layers if not resuming training
        if self.cfg.training.resume_training:
            model_summary(self.model)
            self.augmented_model = self.model
        else:
            model_summary(self.model)
            input_shape = tuple(self.model.inputs[0].shape[1:])
            self.augmented_model = _add_preprocessing_layers(
                self.model,
                input_shape=input_shape,
                scale=self.cfg.preprocessing.rescaling.scale,
                offset=self.cfg.preprocessing.rescaling.offset,
                mean=getattr(self.cfg.preprocessing.normalization, 'mean', 0.0),
                std=getattr(self.cfg.preprocessing.normalization, 'std', 1.0),
                data_augmentation=self.cfg.data_augmentation,
                batches_per_epoch=len(self.train_ds)
            )
            self.augmented_model = _enhance_model_with_AutoDNNICModelWrapper(self.augmented_model)
            self.augmented_model.compile(
                loss=get_loss(num_classes=self.num_classes, model=self.augmented_model),
                metrics=['accuracy'],
                optimizer=get_optimizer(cfg=self.cfg.training.optimizer)
            )
            
        # Add additional loss if provided
        if self.additional_loss:
            self.augmented_model.set_additional_loss_fn(self.additional_loss)

        # Configure MultiResCallback if applicable
        data_aug_args = DefaultMunch.fromDict(self.cfg.data_augmentation.config)
        if data_aug_args.random_periodic_resizing is not None:
            rpr = DefaultMunch.fromDict(data_aug_args.random_periodic_resizing)
            if rpr.image_sizes is not None:
                self.cfg.training.callbacks['MultiResCallback'] = DefaultMunch.fromDict({
                    'image_sizes': rpr.image_sizes,
                    'period': rpr.period if rpr.period is not None else 10
                })
            else:
                print("[WARNING]: 'random_periodic_resizing' can't be used because [image_sizes] argument is missing.")

        # Generate callbacks
        self.callbacks = _get_callbacks(
            callbacks_dict=self.cfg.training.callbacks,
            output_dir=self.output_dir,
            saved_models_dir=self.saved_models_dir,
            logs_dir=self.cfg.general.logs_dir
        )

    def save_and_evaluate(self):
        """
        Saves the best model and evaluates it on validation and test datasets.
        """
        # Load the best model checkpoint
        models_dir = os.path.join(self.output_dir, self.saved_models_dir)
        checkpoint_filepath = os.path.join(models_dir, "best_augmented_model.keras")
        checkpoint_model = tf.keras.models.load_model(
            checkpoint_filepath,
            custom_objects={'DataAugmentationLayer': DataAugmentationLayer}
        )
        output_model_input_shape = tuple(self.model.inputs[0].shape)
        checkpoint_model = _extract_model_from_AutoDNNICModelWrapper(checkpoint_model)
        best_model = checkpoint_model.layers[-1]
        best_model, _ = change_model_input_shape(best_model, output_model_input_shape)
        best_model.compile(loss=get_loss(self.num_classes, best_model), metrics=['accuracy'])
        best_model_path = os.path.join(self.output_dir, f"{self.saved_models_dir}/best_model.keras")
        best_model.save(best_model_path)
        setattr(best_model, 'model_path', best_model_path)
        print('[INFO] : Training complete.')
        return best_model

    def accumulate_gradients(self, num_stop=10000):
        """
        Accumulate gradients over a specified number of training samples.
        
        This method is used for gradient-based analysis such as Fisher information
        calculation in pruning algorithms.
        
        Args:
            num_stop (int): Maximum number of samples to process. Defaults to 10000.
        
        Returns:
            list: Accumulated and averaged gradients for each trainable weight.
        """
        self.prepare()
        self.enable_determinism()
        
        # Use the calculate_gradients method from STICModelWrapper
        accumulated_gradients = self.augmented_model.calculate_gradients(
            self.train_ds, 
            num_stop=num_stop
        )
        
        return accumulated_gradients
