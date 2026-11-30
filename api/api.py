# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/
import collections
import fnmatch
import texttable
import os

# for common registries
from common.registries.dataset_registry import DATASET_WRAPPER_REGISTRY
from common.registries.model_registry import MODEL_WRAPPER_REGISTRY
from common.registries.trainer_registry import TRAINER_WRAPPER_REGISTRY
from common.registries.quantizer_registry import QUANTIZER_WRAPPER_REGISTRY
from common.registries.evaluator_registry import EVALUATOR_WRAPPER_REGISTRY
from common.registries.predictor_registry import PREDICTOR_WRAPPER_REGISTRY
from common.registries.compressor_registry import COMPRESSOR_WRAPPER_REGISTRY
from common.utils import LOGGER

# for tensorflow based image classification
import image_classification.tf.wrappers.datasets        # this is done so that registeration happens before get_dataloader is called
import image_classification.tf.wrappers.models          # this is done so that registeration happens before get_model is called
import image_classification.tf.wrappers.training        # this is done so that registeration happens before get_trainer is called
import image_classification.tf.wrappers.quantization    # this is done so that registeration happens before get_quantizer is called
import image_classification.tf.wrappers.evaluation      # this is done so that registeration happens before get_evaluator is called
import image_classification.tf.wrappers.prediction      # this is done so that registeration happens before get_predictor is called
import image_classification.tf.wrappers.compression     # this is done so that registeration happens before get_compressor is called

# for pytorch based image classification
import image_classification.pt.wrappers.datasets    # this is done so that registeration happens before get_dataloader is called
import image_classification.pt.wrappers.models      # this is done so that registeration happens before get_model is called
import image_classification.pt.wrappers.training    # this is done so that registeration happens before get_trainer is called
import image_classification.pt.wrappers.quantization    # this is done so that registeration happens before get_quantizer is called
import image_classification.pt.wrappers.evaluation      # this is done so that registeration happens before get_evaluator is called
import image_classification.pt.wrappers.prediction  # this is done so that registeration happens before get_evaluator is called

# for audio event detection
import audio_event_detection.tf.wrappers.models.standard_models
import audio_event_detection.tf.wrappers.datasets
import audio_event_detection.tf.wrappers.training
import audio_event_detection.tf.wrappers.evaluation
import audio_event_detection.tf.wrappers.quantization
import audio_event_detection.tf.wrappers.prediction

# for depth estimation
import depth_estimation.tf.wrappers.datasets
import depth_estimation.tf.wrappers.prediction

# for instance segmentation
import instance_segmentation.tf.wrappers.datasets
import instance_segmentation.tf.wrappers.prediction

# for tensorflow based object detection
import object_detection.tf.wrappers.models.standard_models
import object_detection.tf.wrappers.models.custom_models
import object_detection.tf.wrappers.datasets            # this is done so that registeration happens before get_dataloader is called
import object_detection.tf.wrappers.prediction          # this is done so that registeration happens before get_predictor is called
import object_detection.tf.wrappers.evaluation          # this is done so that registeration happens before get_evaluator is called
import object_detection.tf.wrappers.quantization        # this is done so that registeration happens before get_quantizer is called
import object_detection.tf.wrappers.training            # this is done so that registeration happens before get_trainer is called
import object_detection.tf.wrappers.compression         # this is done so that registeration happens before get_compressor is called

# for pytorch based object detection
import object_detection.pt.wrappers.models
import object_detection.pt.wrappers.datasets
import object_detection.pt.wrappers.training
import object_detection.pt.wrappers.evaluation
import object_detection.pt.wrappers.prediction  # enable prediction for PyTorch models

# for pose estimation
import pose_estimation.tf.wrappers.datasets             # this is done so that registeration happens before get_dataloader is called
import pose_estimation.tf.wrappers.models.custom_models # this is done so that registeration happens before get_model is called
import pose_estimation.tf.wrappers.training             # this is done so that registeration happens before get_trainer is called
import pose_estimation.tf.wrappers.evaluation           # this is done so that registeration happens before get_evaluator is called
import pose_estimation.tf.wrappers.quantization         # this is done so that registeration happens before get_quantizer is called
import pose_estimation.tf.wrappers.prediction           # this is done so that registeration happens before get_predictor is called

# for neural style transfer
import neural_style_transfer.tf.wrappers.datasets       # this is done so that registeration happens before get_dataloader is called
import neural_style_transfer.tf.wrappers.prediction     # this is done so that registeration happens before get_dataloader is called

# for re-identification
import re_identification.tf.wrappers.models.standard_models

# for semantic segmentation
import semantic_segmentation.tf.wrappers.models  # triggers registration of standard & custom models via __init__
import semantic_segmentation.tf.wrappers.datasets
import semantic_segmentation.tf.wrappers.training
import semantic_segmentation.tf.wrappers.evaluation
import semantic_segmentation.tf.wrappers.prediction
import semantic_segmentation.tf.wrappers.quantization

# for pytorch based semantic segmentation
import semantic_segmentation.pt.wrappers.models
import semantic_segmentation.pt.wrappers.datasets
import semantic_segmentation.pt.wrappers.training
import semantic_segmentation.pt.wrappers.evaluation
import semantic_segmentation.pt.wrappers.prediction 
import semantic_segmentation.pt.wrappers.quantization 

# for pytorch based gaze estimation
import gaze_estimation.pt.wrappers.datasets
import gaze_estimation.pt.wrappers.models
import gaze_estimation.pt.wrappers.prediction
import gaze_estimation.pt.wrappers.evaluation
import gaze_estimation.pt.wrappers.training
import gaze_estimation.pt.wrappers.quantization

# for arc fault detection
import arc_fault_detection.tf.wrappers.models.custom_models
import arc_fault_detection.tf.wrappers.models.standard_models
import arc_fault_detection.tf.wrappers.datasets
import arc_fault_detection.tf.wrappers.quantization
import arc_fault_detection.tf.wrappers.training
import arc_fault_detection.tf.wrappers.evaluation
import arc_fault_detection.tf.wrappers.prediction

# for speech enhancement
import speech_enhancement.pt.wrappers.models.custom_models
import speech_enhancement.pt.wrappers.datasets
import speech_enhancement.pt.wrappers.evaluation
import speech_enhancement.pt.wrappers.quantization
import speech_enhancement.pt.wrappers.training

# for human_activity_recognition
import human_activity_recognition.tf.wrappers.models.custom_models
import human_activity_recognition.tf.wrappers.datasets
import human_activity_recognition.tf.wrappers.training
import human_activity_recognition.tf.wrappers.evaluation

# for hand posture
import hand_posture.tf.wrappers.models.custom_models
import hand_posture.tf.wrappers.datasets
import hand_posture.tf.wrappers.training
import hand_posture.tf.wrappers.evaluation

# for time_series_regression (tsai)
import time_series_regression.tsai_adapter.wrappers.models
import time_series_regression.tsai_adapter.wrappers.datasets
import time_series_regression.tsai_adapter.wrappers.training
import time_series_regression.tsai_adapter.wrappers.quantization
import time_series_regression.tsai_adapter.wrappers.evaluation
import time_series_regression.tsai_adapter.wrappers.prediction

# for time_series_classification (tsai)
import time_series_classification.tsai_adapter.wrappers.models
import time_series_classification.tsai_adapter.wrappers.datasets
import time_series_classification.tsai_adapter.wrappers.training
import time_series_classification.tsai_adapter.wrappers.quantization
import time_series_classification.tsai_adapter.wrappers.evaluation
import time_series_classification.tsai_adapter.wrappers.prediction

from common.model_utils.tf_model_loader import load_model_from_path, fetch_exact_pretrained_model
from pathlib import Path
import torch
import tensorflow as tf
import onnxruntime


__all__ = ['get_dataloaders',
           "get_model",
           "get_trainer",
           "get_quantizer",
           "get_evaluator",
           "get_predictor",
           "list_models",
           "list_models_by_dataset",
           # AutoDNN specific APIs
           "get_compressor",
           "get_autodnn_evaluator",
           "get_autodnn_trainer",
           ]

def get_dataloaders(cfg):
    """
    Tries to find a matching dataloader creation wrapper function in the registry and uses it to create a new dataloder dict.

    returns datasplits in the following format:
    {
       'train': train_data_loader,
       'valid': valid_data_loader,
       'quantization': quantization_data_loader,
       'test' : test_data_loader
       'predict' : predict_data_loader
    }
    TODO : add other keys like val, quant
    """
    #if mode not in ["benchmarking", "deployment"]:
    if cfg.dataset.dataset_name != "<unnamed>":
        data_split_wrapper_fn = DATASET_WRAPPER_REGISTRY.get(framework=cfg.model.framework,
                                                             dataset_name=cfg.dataset.dataset_name,
                                                             use_case=cfg.use_case)
                                                             
        # The registered function expects a single cfg object
        return data_split_wrapper_fn(cfg)
    else:
        return {'train': None, 'valid': None, 'quantization': None, 'test': None, 'predict': None,}


def get_model(cfg):
    """
    Tries to find a matching model creation wrapper function in the registry and uses it to create a new model object.
    """
    allowed_exts = [".keras", ".h5", ".tflite", ".onnx", ".pkl"]
    model_path = getattr(cfg.model, "model_path", None)
    if model_path:
        _, ext = os.path.splitext(model_path)
        if ext.lower() in allowed_exts:
            LOGGER.info(f"Loading model from {model_path}")
            model = load_model_from_path(cfg, model_path)
            return model
    
    if (cfg.operation_mode not in ["training", "chain_tb", "chain_tqe", "chain_tqeb", "chain_tbqeb"] and model_path is None) :
        model = fetch_exact_pretrained_model(cfg)
        return model 
    else:
        model_func = MODEL_WRAPPER_REGISTRY.get(model_name=cfg.model.model_name.lower(),
                                                    use_case=cfg.use_case,
                                                    framework=cfg.model.framework)
        
    # The registered function expects a single cfg object
    model = model_func(cfg)
    saved_model_dir = os.path.join(cfg.output_dir, cfg.general.saved_models_dir)
    os.makedirs(saved_model_dir, exist_ok=True)
    if cfg.model.framework == 'tf':
        saved_model = Path(saved_model_dir, cfg.model.model_name, cfg.model.model_name+".keras")
        saved_model.parent.mkdir(exist_ok=True)
        model.save(saved_model)
        setattr(model, 'model_path', saved_model)
        cfg.model.model_path = saved_model

    return model


def get_trainer(dataloaders, model, cfg):
    """
    Returns an instance of the trainer class from registry.
    """
    trainer_cls = TRAINER_WRAPPER_REGISTRY.get(
        trainer_name=cfg.training.trainer_name,
        framework=cfg.model.framework,
        use_case=cfg.use_case
    )

    # The registered function expects dataloaders, model and full config
    return trainer_cls(dataloaders=dataloaders, model=model, cfg=cfg)


def get_quantizer(dataloaders, model, cfg):
    """
    Returns an instance of the quantizer class from registry.
    """
    quantizer_cls = QUANTIZER_WRAPPER_REGISTRY.get(
        quantizer_name=cfg.quantization.quantizer.lower(),
        framework=cfg.model.framework,
        use_case=cfg.use_case
    )

    # The registered function expects dataloaders, model and full config
    return quantizer_cls(dataloaders=dataloaders, model=model, cfg=cfg)

def get_evaluator(dataloaders, model, cfg):
    """
    Returns an instance of the evaluator class from registry.
    """
    if cfg.use_case in ("time_series_regression", "time_series_classification"):
        if isinstance(model, onnxruntime.InferenceSession):
            evaluator_name = "onnx_evaluator"
        else:
            evaluator_name = "tsai_evaluator"
    elif isinstance(model, tf.keras.Model):
        evaluator_name = "keras_evaluator"
    elif 'Interpreter' in str(type(model)):
        evaluator_name = "tflite_evaluator"
    elif isinstance(model, onnxruntime.InferenceSession):
        evaluator_name = "onnx_evaluator"
    elif isinstance(model, torch.nn.Module):
        model_name = cfg.model.model_name.lower()
        # Will not work if user is providing custom format.
        if "ssd" in model_name:
            evaluator_name = "ssd" 
        # ---- YOLOD----
        elif "yolod" in model_name:
            evaluator_name = "yolod"
        else : 
            evaluator_name = "torch_evaluator"        
    else:
        raise TypeError("Unsupported model type for evaluation")

    evaluator_cls = EVALUATOR_WRAPPER_REGISTRY.get(
        evaluator_name=evaluator_name,
        framework=cfg.model.framework,
        use_case=cfg.use_case,   
    )

    return evaluator_cls(dataloaders=dataloaders, model=model, cfg=cfg)


def get_predictor(dataloaders, model, cfg):
    """
    Returns an instance of the predictor class from registry.
    """
    if cfg.use_case in ("time_series_regression", "time_series_classification"):
        if isinstance(model, onnxruntime.InferenceSession):
            predictor_name = "onnx_predictor"
        else:
            predictor_name = "tsai_predictor"
    elif isinstance(model, tf.keras.Model):
        predictor_name = "keras_predictor"
    elif 'Interpreter' in str(type(model)):
        predictor_name = "tflite_predictor"
    elif isinstance(model, onnxruntime.InferenceSession):
        predictor_name = "onnx_predictor"
    else:
        raise TypeError("Unsupported model type for predictor")

    predictor_cls = PREDICTOR_WRAPPER_REGISTRY.get(
        predictor_name=predictor_name,
        framework=cfg.model.framework,
        use_case=cfg.use_case
    )

    # The registered function expects dataloaders, model and full config
    return predictor_cls(dataloaders=dataloaders, model=model, cfg=cfg)


def list_models(
    filter_string='',
    match_all=True,
    print_table=True,
    with_checkpoint=False,
):
    """
    A helper function to list all existing models based on text filters
    You can provide list of strings like model_name, use_case, framework.
    It will print a table of corresponding available models

    :param filter: a string or list of strings containing model name, use_case , framework or "model_name_use_case_framework"
    to use as a filter
    :param print_table: Whether to print a table with matched models (if False, return as a list)
    """
    #print(MODEL_WRAPPER_REGISTRY.registry_dict.keys())
    if with_checkpoint:
        all_model_keys = MODEL_WRAPPER_REGISTRY.pretrained_models.keys()
    else:
        all_model_keys = MODEL_WRAPPER_REGISTRY.registry_dict.keys()
    all_models = {
        model_key.model_name + '_' + model_key.use_case + '_' + model_key.framework: model_key
        for model_key in all_model_keys
    }
    models = set()
    include_filters = (
        filter_string if isinstance(filter_string, (tuple, list)) else [filter_string]
    )
    matched_sets = []
    for keyword in include_filters:
        matched = set(fnmatch.filter(all_models.keys(), f'*{keyword}*'))
        matched_sets.append(matched)   # append always, even if empty

    if match_all:
        # If ANY matched set is empty → intersection is empty
        if any(len(s) == 0 for s in matched_sets):
            models = set()
        else:
            models = set.intersection(*matched_sets)
    else:
        # match_any behavior (if you need it)
        models = set().union(*matched_sets)

    found_model_keys = [all_models[model] for model in sorted(models)]

    if not print_table:
        return found_model_keys

    # Build a table with counts per model name (dataset_name removed)
    model_counts = collections.Counter(mk.model_name for mk in found_model_keys)

    table = texttable.Texttable()
    rows = [['Model name', 'Count']]
    for model_name, count in model_counts.items():
        rows.append([model_name, count])

    table.add_rows(rows)
    LOGGER.info(table.draw())

    return found_model_keys


def list_models_by_dataset(dataset_name, with_checkpoint=False):
    return [
        model_key.model_name
        for model_key in list_models(dataset_name, print_table=False, with_checkpoint=with_checkpoint)
        if model_key.dataset_name == dataset_name
    ]


def get_compressor(cfg):
    """
    Returns an instance of the compressor class from registry.
    """
    compressor_name = getattr(cfg.compression, 'compressor_name', None) or 'autodnn_compressor'
    compressor_cls = COMPRESSOR_WRAPPER_REGISTRY.get(
        compressor_name=compressor_name,
        framework=cfg.model.framework,
        use_case=cfg.use_case
    )

    return compressor_cls(cfg=cfg)


def get_autodnn_evaluator(dataloaders, model, cfg):
    """
    Returns an instance of the evaluator class from registry.
    """
    if isinstance(model, tf.keras.Model):
        evaluator_name = "autodnn_evaluator"
    else:
        raise TypeError("Unsupported model type for evaluation")

    evaluator_cls = EVALUATOR_WRAPPER_REGISTRY.get(
        evaluator_name=evaluator_name,
        framework=cfg.model.framework,
        use_case=cfg.use_case,   
    )

    return evaluator_cls(dataloaders=dataloaders, model=model, cfg=cfg)

def get_autodnn_trainer(dataloaders, model, cfg):
    """
    Returns an instance of the trainer class from registry.
    """
    if isinstance(model, tf.keras.Model):
        trainer_name = "autodnn_trainer"
    else:
        raise TypeError("Unsupported model type for training")

    trainer_cls = TRAINER_WRAPPER_REGISTRY.get(
        trainer_name=trainer_name,
        framework=cfg.model.framework,
        use_case=cfg.use_case,   
    )

    return trainer_cls(dataloaders=dataloaders, model=model, cfg=cfg)