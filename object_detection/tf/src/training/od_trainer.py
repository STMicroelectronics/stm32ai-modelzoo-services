# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022-2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
import numpy as np
from pathlib import Path
from timeit import default_timer as timer
from datetime import timedelta
from typing import List, Optional, Dict

import tensorflow as tf
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

# Suppress TF warnings
import logging
logging.getLogger('mlflow.tensorflow').setLevel(logging.ERROR)
logging.getLogger('tensorflow').setLevel(logging.ERROR)

from common.utils import (
    log_to_file, log_last_epoch_history,
    model_summary, vis_training_curves, parse_random_periodic_resizing,
    check_training_determinism, get_full_model_path
)
from common.training import set_frozen_layers, get_optimizer, set_dropout_rate
from object_detection.tf.src.utils import change_yolo_model_number_of_classes, change_yolo_x_model_number_of_classes
from object_detection.tf.src.models import model_family
from object_detection.tf.src.training.utils.callbacks import get_callbacks
from object_detection.tf.src.training.utils.yolo.yolo_train_model import YoloTrainingModel
from object_detection.tf.src.training.utils.yolo.yolo_x_train_model import YoloXTrainingModel

class ODTrainer:
    """
    Object detection trainer.

    Public workflow:
        trainer.prepare()
        trainer.enable_determinism()
        trainer.fit()
        best_model = trainer.save_and_evaluate()
        # or simply: best_model = trainer.train()

    YoloTrainingModel and YoloXTrainingModel wraps
    base model with preprocessing and data augmentation.
    """
    def __init__(self, cfg: DictConfig, model: tf.keras.Model, dataloaders: Dict[str, tf.data.Dataset], additional_loss=None):
        """
        Initialize trainer with configuration, base model and dataloaders.

        Args:
            cfg: Hydra DictConfig containing all sections.
            model: Base segmentation backbone/head tf.keras.Model.
            dataloaders: Dict with keys 'train', 'valid', optional 'test' mapping to tf.data.Dataset.
            additional_loss: Optional additional loss function to be used during training.
        """
        self.cfg = cfg
        self.base_model = model
        self.train_ds = dataloaders.get('train')
        self.valid_ds = dataloaders.get('valid')
        self.test_ds = dataloaders.get('test')
        self.output_dir = Path(HydraConfig.get().runtime.output_dir)
        self.saved_models_dir = os.path.join(self.output_dir, cfg.general.saved_models_dir)
        self.callbacks = None
        self.history = None
        self.train_model = None
        self.class_names = cfg.dataset.class_names
        self.num_classes = len(self.class_names)
        self.additional_loss = additional_loss

    def prepare(self):
        """
        Prepare training artifacts:
          - Create output directories.
          - Log dataset/model info.
          - Adjust number of classes.
          - Freeze layers if requested.
          - Wrap model in SegmentationTrainingModel (adds preprocessing & augmentation).
          - Compile wrapped model.
          - Instantiate callbacks.
        """
        Path(self.saved_models_dir).mkdir(parents=True, exist_ok=True)
        train_batches = sum(1 for _ in self.train_ds) if self.train_ds is not None else 0
        valid_batches = sum(1 for _ in self.valid_ds) if self.valid_ds is not None else 0
        test_batches = sum(1 for _ in self.test_ds) if self.test_ds is not None else 0
        print("Dataset stats:")
        print("  classes:", self.num_classes)
        print("  training batches:", train_batches)
        print("  validation batches:", valid_batches)
        print("  test batches:" if self.test_ds else "  no test set", test_batches if self.test_ds else "")

        # Log dataset and model info
        log_to_file(self.output_dir, f"Dataset : {self.cfg.dataset.dataset_name}")
        if self.cfg.model.model_name:
            log_to_file(self.output_dir, f"Model name : {self.cfg.model.model_name}")
            print(f"[INFO] : using {self.cfg.model.model_name} model")
            if self.cfg.model.pretrained_weights:
                print(f"[INFO] : Initialized model with '{self.cfg.model.pretrained_weights}' pretrained weights")
                log_to_file(self.output_dir,(f"Pretrained weights : {self.cfg.model.pretrained_weights}"))

        elif self.cfg.model.model_path:
            print(f"[INFO] : The model type is {self.cfg.model.model_path}")
            log_to_file(self.output_dir, f"Model type : {self.cfg.model.model_type}")
            print(f"[INFO] : using {self.cfg.model.model_path} model")
            log_to_file(self.output_dir, f"Model file : {self.cfg.model.model_path}")
            if self.cfg.model.model_type in ["yolov2t","st_yololcv1"]:
                self.base_model = change_yolo_model_number_of_classes(self.base_model,num_classes=self.num_classes,
                                                            num_anchors=len(self.cfg.postprocessing.yolo_anchors))
            elif self.cfg.model.model_type in ["st_yoloxn"]:
                self.base_model = change_yolo_x_model_number_of_classes(self.base_model,num_classes=self.num_classes,
                                                            num_anchors=len(self.cfg.postprocessing.yolo_anchors))

        self.base_model.compile()
        base_model_path = os.path.join(self.saved_models_dir, "base_model.keras")
        self.base_model.save(base_model_path)

        if getattr(self.cfg.training, "frozen_layers", None) and self.cfg.training.frozen_layers != "None":
            set_frozen_layers(self.base_model, frozen_layers=self.cfg.training.frozen_layers)

        # Set rate on dropout layer if any
        if getattr(self.cfg.training, "dropout", None) and self.cfg.training.dropout:
            set_dropout_rate(self.base_model, dropout_rate=self.cfg.training.dropout)

        model_summary(self.base_model)
        
        print("Metrics calculation parameters:")
        print("  confidence threshold:", self.cfg.postprocessing.confidence_thresh)
        print("  NMS IoU threshold:", self.cfg.postprocessing.NMS_thresh)
        print("  max detection boxes:", self.cfg.postprocessing.max_detection_boxes)
        print("  metrics IoU threshold:", self.cfg.postprocessing.IoU_eval_thresh)

        scale = self.cfg.preprocessing.rescaling.scale
        offset = self.cfg.preprocessing.rescaling.offset
        pixels_range = (offset, scale * 255 + offset)
        
        # Get the number of groundtruth labels used in the datasets
        _, labels = iter(self.train_ds).next()
        num_labels = int(tf.shape(labels)[1])

        # Get the size of the validation set
        val_dataset_size = sum([x.shape[0] for x, _ in self.valid_ds])
        exmpl,_  = iter(self.valid_ds).next()
        batch_size = exmpl.shape[0]
        
        #change number of classes in the model if needed
        model_input_shape = self.cfg.model.input_shape
        if None in tuple(model_input_shape):
            raise ValueError(f"\nThe model input shape is unspecified. Got {str(model_input_shape)}\n"
                            "Unable to proceed with training.")
        
        if model_family(self.cfg.model.model_type) == "yolo":
            cpp = self.cfg.postprocessing

            print("Using Yolo anchors:")
            for anchor in cpp.yolo_anchors:
                print(" ", anchor)

            data_augmentation_cfg = self.cfg.data_augmentation.config if self.cfg.data_augmentation else None

            # Create the custom model
            self.train_model = YoloTrainingModel(
                                self.base_model,
                                network_stride=cpp.network_stride,
                                num_classes=self.num_classes,
                                num_labels=num_labels,
                                anchors=cpp.yolo_anchors,
                                data_augmentation_cfg=data_augmentation_cfg,
                                val_dataset_size=val_dataset_size,
                                batch_size=batch_size,
                                pixels_range=pixels_range,
                                image_size=model_input_shape[:2],
                                max_detection_boxes=cpp.max_detection_boxes,
                                nms_score_threshold=cpp.confidence_thresh,
                                nms_iou_threshold=cpp.NMS_thresh,
                                metrics_iou_threshold=cpp.IoU_eval_thresh)
            if self.additional_loss is not None:
                self.train_model.set_additional_loss_fn(self.additional_loss)
        elif model_family(self.cfg.model.model_type) == "st_yoloxn":
            cpp = self.cfg.postprocessing

            print("Using Yolo anchors:")
            for anchor in cpp.yolo_anchors:
                print(" ", anchor)

            if self.cfg.training.model is not None:
                ctm = self.cfg.training.model
                print("Using depth_mult: ",ctm.depth_mult)
                print("Using width_mult: ",ctm.width_mult)

            data_augmentation_cfg = self.cfg.data_augmentation.config if self.cfg.data_augmentation else None

            # Create the custom model
            self.train_model = YoloXTrainingModel(
                                self.base_model,
                                network_stride=cpp.network_stride,
                                num_classes=self.num_classes,
                                num_labels=num_labels,
                                anchors=cpp.yolo_anchors,
                                data_augmentation_cfg=data_augmentation_cfg,
                                val_dataset_size=val_dataset_size,
                                batch_size=batch_size,
                                pixels_range=pixels_range,
                                image_size=model_input_shape[:2],
                                max_detection_boxes=cpp.max_detection_boxes,
                                nms_score_threshold=cpp.confidence_thresh,
                                nms_iou_threshold=cpp.NMS_thresh,
                                metrics_iou_threshold=cpp.IoU_eval_thresh)

            if self.additional_loss is not None:
                self.train_model.set_additional_loss_fn(self.additional_loss)

        self.train_model.compile(optimizer=get_optimizer(self.cfg.training.optimizer))
        if self.cfg.training.resume_training:
            self._restore_optimizer_state()
        
        # If multi-resolution is used, we need to check that the
        # random image sizes are compatible with the network stride.
        image_sizes = None
        period = None
        if self.cfg.data_augmentation:
            cda = self.cfg.data_augmentation #cfg.data_augmentation.config
            cpp = self.cfg.postprocessing
            message = "\nPlease check the `random_periodic_resizing` section in your configuration file."
            if "random_periodic_resizing" in cda:
                # Parse the random image sizes and check that
                # they are compatible with the network stride
                image_sizes = parse_random_periodic_resizing(cda.random_periodic_resizing, cpp.network_stride)
                period = self.cfg.data_augmentation.config.random_periodic_resizing.period

        # Set up callbacks
        tensorboard_log_dir = os.path.join(self.output_dir, self.cfg.general.logs_dir)
        metrics_dir = os.path.join(self.output_dir, self.cfg.general.logs_dir, "metrics")
        
        self.callbacks = get_callbacks(
                    cfg=self.cfg.training.callbacks,
                    base_model=self.base_model,
                    model_input_shape=self.cfg.model.input_shape,
                    num_classes=self.num_classes,
                    iou_eval_threshold=self.cfg.postprocessing.IoU_eval_thresh,
                    image_sizes=image_sizes,
                    period=period,
                    saved_models_dir=self.saved_models_dir,
                    log_dir=tensorboard_log_dir,
                    metrics_dir=metrics_dir)

    def enable_determinism(self):
        """
        Enable deterministic TensorFlow operations if cfg.general.deterministic_ops is True.

        Falls back to non-deterministic if verification fails.
        """
        if getattr(self.cfg.general, "deterministic_ops", False):
            sample = self.train_ds.take(1)
            tf.config.experimental.enable_op_determinism()
            if not check_training_determinism(self.train_model, sample):
                print("[WARNING] Some ops are not deterministic, disabling determinism.")
                tf.config.experimental.enable_op_determinism.__globals__['_pywrap_determinism'].enable(False)

    def _restore_optimizer_state(self):
        """
        Restore optimizer state for resume training from ``last_optimizer.npz``.

        The state file is expected next to ``cfg.model.model_path`` and is loaded
        into the wrapper optimizer attached to ``self.train_model``.
        Restoration is best-effort: if the file is missing, variable counts do not
        match, or variable shapes differ, training continues with a fresh optimizer
        state.
        """
        model_dir = os.path.dirname(os.path.abspath(self.cfg.model.model_path))
        opt_path = os.path.join(model_dir, "last_optimizer.npz")
        if not os.path.isfile(opt_path):
            print(f"[WARNING] : Resume training enabled but {opt_path} was not found. Using a fresh optimizer state.")
            return

        try:
            self.train_model.optimizer.build(self.train_model.trainable_weights)
            with np.load(opt_path) as data:
                opt_vars = list(self.train_model.optimizer.variables)
                saved_keys = sorted(data.files, key=lambda x: int(x.replace('arr_', '')))

                if len(opt_vars) != len(saved_keys):
                    print(f"[WARNING] : Optimizer variable count mismatch (current={len(opt_vars)}, saved={len(saved_keys)}). Using a fresh optimizer state.")
                    return

                for var, key in zip(opt_vars, saved_keys):
                    if tuple(var.shape) != tuple(data[key].shape):
                        print(f"[WARNING] : Optimizer shape mismatch for {var.name} (current={tuple(var.shape)}, saved={tuple(data[key].shape)}). Using a fresh optimizer state.")
                        return

                for var, key in zip(opt_vars, saved_keys):
                    var.assign(data[key])

            print(f"[INFO] : Restored optimizer state from {opt_path}")
        except Exception as err:
            print(f"[WARNING] : Failed to restore optimizer state from {opt_path}. Using fresh optimizer state. Error: {err}")

    def fit(self):
        """
        Execute Keras fit loop on wrapped training model.

        Handles optional dry-run (steps_per_epoch override), logs runtime,
        and records final epoch metrics. Optionally plots curves.
        """
        print("[INFO] : Starting training")
        steps_per_epoch = self.cfg.training.dryrun if getattr(self.cfg.training, "dryrun", None) else None
        initial_epoch = getattr(self.cfg.training, "start_epoch", None) or 0
        # Also limit validation steps in dry run to avoid full validation set evaluation
        validation_steps = steps_per_epoch if self.valid_ds is not None else None

        start_time = timer()
        self.history = self.train_model.fit(
            self.train_ds,
            validation_data=self.valid_ds,
            epochs=self.cfg.training.epochs,
            initial_epoch=initial_epoch,
            callbacks=self.callbacks,
            steps_per_epoch=steps_per_epoch,
            validation_steps=validation_steps,
        )
        end_time = timer()
        # Log the last epoch history
        last_epoch = log_last_epoch_history(self.cfg, self.output_dir)
        # Calculate and log the runtime in the log file
        fit_run_time = int(end_time - start_time)
        avg_time = round(fit_run_time / (int(last_epoch) + 1), 2)
        print("Training runtime:", str(timedelta(seconds=fit_run_time)))
        log_to_file(self.output_dir, f"Training runtime : {fit_run_time} s\nAverage time per epoch : {avg_time} s")

    def save(self):
        """
        Save best and last models by loading stored weights into base model.
        Evaluates best model on validation and test datasets if provided.

        Returns:
            best_model (tf.keras.Model): Unwrapped model loaded with best weights.
        """
        best_weights_path = os.path.join(self.saved_models_dir, "best_weights.weights.h5")
        best_model_path = os.path.join(self.saved_models_dir, "best_model.keras")
        last_weights_path = os.path.join(self.saved_models_dir, "last_weights.weights.h5")
        last_model_path = os.path.join(self.saved_models_dir, "last_model.keras")

        # Save the last and the best models
        self.base_model.load_weights(best_weights_path)
        self.base_model.save(best_model_path)
        self.base_model.load_weights(last_weights_path)
        self.base_model.save(last_model_path)
        full_model_path = get_full_model_path(cfg=self.cfg,
                                              output_extension="keras",
                                              action="training")
        self.base_model.save(full_model_path)
        print("[INFO] Saved trained models:")
        print("  best model:", best_model_path)
        print("  last model:", last_model_path)

        # Load the best model as an object and pass to evaluate
        best_model = tf.keras.models.load_model(best_model_path, compile=False)
        setattr(best_model, 'model_path', full_model_path)
        print('[INFO] : Training complete.')
        
        return best_model

    def train(self):
        """
        Convenience orchestration method running:
          prepare -> enable_determinism -> fit -> save_and_evaluate

        Returns:
            best_model (tf.keras.Model)
        """
        self.prepare()
        self.enable_determinism()
        self.fit()
        return self.save()
    
    def accumulate_gradients(self, num_stop=10000):
        self.prepare()
        self.enable_determinism()
        return self.train_model.calculate_gradients(self.train_ds, num_stop=num_stop)
