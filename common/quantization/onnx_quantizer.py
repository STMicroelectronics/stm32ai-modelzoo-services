# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/
from datetime import datetime
import glob
import pathlib
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
import logging
import numpy as np
import onnx
import tensorflow as tf
import onnxruntime
from onnx import version_converter, checker
from onnxruntime import quantization
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)
import os
from typing import List
from common.utils import get_full_model_path

from .quant_utils import get_weights_activations_quant_type, get_calibration_method, quant_optimization
from .external_quant_utilities import external_quantization
from .weights_optimization import zero_non_significant_weights
from common.evaluation import model_is_quantized
from common.optimization import model_formatting_ptq_per_tensor, fold_bn
from common.onnx_utils import onnx_model_converter, fold_batch_norm

def update_opset(input_model, target_opset, export_dir):
    """
    updates the opset of an onnx model
    inputs:
        input_model: path of the input model.
        target_opset: the target opset model is to be updated to.
    """
    # ir_version in function of opset
    ir_version_dict = {21: 10,
                       20: 9,
                       19: 9,
                       18: 8,
                       17: 8,
                       16: 8,
                       15: 8
                       }

    if not str(input_model).endswith('.onnx'):
        raise TypeError("Error! The model file must be of onnx format!")
    model = onnx.load(input_model)
    # Check the current opset version
    current_opset = model.opset_import[0].version
    if current_opset > target_opset:
        print(f"[INFO] : The model is already using opset {current_opset} > {target_opset}")
        print(f"[INFO] : We keep the model in opset {current_opset} to avoid opset downgrade errors.")
        return input_model

    # Modify the opset version in the model
    converted_model = version_converter.convert_version(model, target_opset)

    # Potentially change ir_version
    print(f"[INFO] : Model current IR version: {converted_model.ir_version}")
    if target_opset >= 15 and converted_model.ir_version != ir_version_dict[target_opset]:
        converted_model.ir_version = ir_version_dict[target_opset]
        print(f"[INFO] : Update model IR version to {converted_model.ir_version} for compatibility with target opset "
              f"{target_opset}")

    # check if the obtained model is valid
    try:
        checker.check_model(converted_model)
    except checker.ValidationError as e:
        print(f"[ERROR] : The model is invalid. {e}")

    opset_model = f'{export_dir}/{os.path.basename(input_model)}'[:-5] + f'_opset{target_opset}.onnx'
    onnx.save(converted_model, opset_model)

    # Load the modified model using ONNX Runtime Check if the model is valid
    session = onnxruntime.InferenceSession(opset_model)
    try:
        session.get_inputs()
    except Exception as e:
        print(f"[ERROR] : An error occurred while loading the modified model: {e}")
        return

    # Replace the original model file with the modified model
    print(f"[INFO] : The model has been converted to opset {target_opset}, IR {converted_model.ir_version} and saved "
          f"at the same location.")
    return opset_model


def quantize_onnx(configs: DictConfig, model_path=None, quantization_samples=None, model: object = None, extra_options: dict = None):
    """
    Quantizes an ONNX model using onnx-runtime.

    Args:
        configs (DictConfig): Configuration dictionary containing quantization and model settings.
        quantization_samples: Calibration/representative dataset as a numpy array (optional).
        model (object, optional): Model object with a model_path attribute, or None to use configs.model.model_path.
        extra_options (dict, optional): Extra options for ONNX quantizer.

    Returns:
        onnxruntime.InferenceSession: Quantized model session with model_path attribute.
    """
    granularity = configs.quantization.granularity.lower()
    target_opset = configs.quantization.target_opset
    output_dir = HydraConfig.get().runtime.output_dir
    export_dir = configs.quantization.export_dir

    # settings for quantization
    weight_type, activ_type = get_weights_activations_quant_type(cfg=configs)
    calibration_method = get_calibration_method(cfg=configs)
    if configs.quantization.onnx_quant_parameters:
        op_types_to_quantize = configs.quantization.onnx_quant_parameters.op_types_to_quantize
        nodes_to_quantize = configs.quantization.onnx_quant_parameters.nodes_to_quantize
        nodes_to_exclude = configs.quantization.onnx_quant_parameters.nodes_to_exclude
    else:
        op_types_to_quantize = None
        nodes_to_quantize = None
        nodes_to_exclude = None

    export_dir = output_dir + (f'/{export_dir}' if export_dir else '')
    if not os.path.isdir(export_dir):
        os.makedirs(export_dir)
    if granularity not in ['per_tensor', 'per_channel']:
        raise TypeError('Not a valid quantization_type!\n',
                        'Only supported options for quantization_type are per_channel, or per_tensor!')

    print(f'[INFO] : Quantizing model : {model_path}')

    tmp_models_dir = pathlib.Path(os.path.join(output_dir, 'auxiliary_models'))
    if not os.path.isdir(tmp_models_dir):
        os.makedirs(tmp_models_dir)
    opset_model = update_opset(input_model=model_path, target_opset=target_opset, export_dir=tmp_models_dir)

    # set the data reader pointing to the representative dataset
    print('[INFO] : Prepare the data reader for the representative dataset...')
    dr = quantization_samples
    print('[INFO] : the data reader is ready')

    # preprocess the model to infer shapes of each tensor
    infer_model = os.path.join(tmp_models_dir, f'{os.path.basename(opset_model)[:-5]}_infer.onnx')

    # our preprocessing with ONNX runtime optimizations
    optimized_model_path = quant_optimization(input_model=opset_model, export_dir=tmp_models_dir)

    # The following code outputs models that are not optimized
    quantization.quant_pre_process(input_model_path=optimized_model_path, #opset_model
                                   output_model_path=infer_model,
                                   skip_optimization=False,
                                   skip_symbolic_shape=True)

    # make sure all nodes are qdq (quantize-dequantize) by default
    if op_types_to_quantize is None:
        float_model = onnx.load(infer_model)
        op_types = [node.op_type for node in float_model.graph.node]
        # We should not be quantizing Constant nodes (they carry shape 
        # control information, such as resize ops values). It causes 
        # changing the graph at runtime and leads to bugs.
        op_list = sorted(set(op_types) - {'Constant'})
        print('[INFO] : The list of operation types to quantize is:')
        print(op_list)
        op_types_to_quantize = op_list

    # prepare quantized onnx model filename
    quant_model = get_full_model_path(cfg=configs,
                                      output_extension="onnx",
                                      action="quantization")
    print(f'[INFO] : Quantizing the model {os.path.basename(model_path)}, please wait...')

    quantize_static(
        infer_model,
        quant_model,
        dr,
        op_types_to_quantize=op_types_to_quantize,
        calibrate_method=calibration_method,
        quant_format=QuantFormat.QDQ,
        per_channel= granularity == 'per_channel',
        weight_type=weight_type,
        activation_type=activ_type,
        nodes_to_quantize=nodes_to_quantize,
        nodes_to_exclude=nodes_to_exclude,
        #optimize_model=False,
        extra_options=extra_options)

    # Load the modified model using ONNX Runtime Check if the model is valid
    model = onnxruntime.InferenceSession(quant_model)
    try:
        model.get_inputs()
    except Exception as e:
        print(f"[ERROR] : An error occurred while quantizing the model: {e}")
        return
    print("Quantized model path:", quant_model)
    setattr(model, 'model_path', quant_model)
    return model

def convert_to_onnx_opset(cfg: DictConfig=None, model=None, output_dir=None):
    """
        Convert the Keras model to ONNX format
        Args:
            cfg: Configuration dictionary containing quantization parameters.
            model: The model to be converted. It can be a TensorFlow Keras model or an ONNX Runtime InferenceSession.
            output_dir: Directory where the converted model will be saved.
        Returns:
            The path to the converted ONNX model.
    """
    tmp_models_dir = pathlib.Path(os.path.join(output_dir, 'auxiliary_models'))
    if not os.path.isdir(tmp_models_dir):
        os.makedirs(tmp_models_dir)
    if isinstance(model, tf.keras.Model):
        converted_model_path = os.path.join(tmp_models_dir, 'converted_model.onnx')
        input_shape = model.inputs[0].shape
        print(f"[INFO] : Converting Keras model to ONNX at {converted_model_path} with input shape {input_shape}")
        onnx_model_converter(input_model_path=model.model_path, target_opset=17, output_dir=converted_model_path,
                            static_input_shape=input_shape,
                            input_channels_last=bool(cfg.model.input_channels_last))
        opset_model = update_opset(converted_model_path, target_opset=cfg.quantization.target_opset, export_dir=tmp_models_dir)
    elif isinstance(model, onnxruntime.InferenceSession):
        print(f"[INFO] : The model is already in ONNX format at {model.model_path}. No conversion needed.")
        opset_model = update_opset(model.model_path, target_opset=cfg.quantization.target_opset, export_dir=tmp_models_dir)

    return opset_model


def quantize_keras_model(cfg: DictConfig, model, opset_model: str=None, data=None, use_external_quantizer: bool=False, qk_config=None, 
                         extra_options: dict=None, output_dir: str=None):
    """
        Quantizes a TensorFlow Keras model and converts it to ONNX format.
        Args:
            cfg: Configuration dictionary containing quantization parameters.
            model: The Keras model to be quantized.
            opset_model: Path to the ONNX model with the updated opset.
            data: The dataset to be used for quantization.
            use_external_quantizer: Flag indicating whether to use an external quantizer (AMD-quark) instead of ONNX quantization tools.
            qk_config: Configuration for the AMD-quark quantizer (if use_external_quantizer is True).
            extra_options: Additional options for quantization (optional).
            output_dir: Directory where the quantized model will be saved.
        Returns:
            The quantized ONNX model as an onnxruntime.InferenceSession object.
    """
    # Optimize the model for per-tensor quantization if specified
    if cfg.quantization.granularity == 'per_tensor' and cfg.quantization.optimize:
        print("[INFO] : Optimizing the model for improved per_tensor quantization...")
        model = model_formatting_ptq_per_tensor(model_origin=model)
        models_dir = pathlib.Path(os.path.join(output_dir, 'auxiliary_models'))
        models_dir.mkdir(exist_ok=True, parents=True)
        model_path = models_dir / "optimized_model.keras"
        model.save(model_path)
        setattr(model, 'model_path', model_path)

    channel_zeroing_threshold = cfg.quantization.onnx_quant_parameters.ChannelZeroingThreshold if cfg.quantization.onnx_quant_parameters else 1e-7
    channel_zeroing_threshold = channel_zeroing_threshold if channel_zeroing_threshold is not None else 1e-7

    if use_external_quantizer:
        zero_non_significant_weights(input_path=opset_model, output_path=opset_model, threshold=channel_zeroing_threshold)
        quantized_model = external_quantization(cfg=cfg, qk_config=qk_config, opset_model=opset_model, data=data, output_dir=output_dir)
    else:       
        quantized_model = quantize_onnx(
            quantization_samples=data,
            model_path=opset_model,
            configs=cfg,
            extra_options=extra_options
            )
    return quantized_model


def quantize_onnx_model(cfg: DictConfig, model=None, opset_model: str=None, data=None, use_external_quantizer: bool=False, 
                        qk_config=None, extra_options: dict=None, output_dir: str=None):
    """
    Quantizes an ONNX model using ONNX quantization tools.
    Args:
        cfg: Configuration dictionary containing quantization parameters.
        model: The ONNX model to be quantized (as an onnxruntime.InferenceSession object).
        opset_model: Path to the ONNX model with the updated opset.
        data: The dataset to be used for quantization.
        use_external_quantizer: Flag indicating whether to use an external quantizer (AMD-quark) instead of ONNX quantization tools.
        qk_config: Configuration for the AMD-quark quantizer (if use_external_quantizer is True).
        extra_options: Additional options for quantization (optional).
        output_dir: Directory where the quantized model will be saved.
    Returns:
        The quantized ONNX model as an onnxruntime.InferenceSession object.
    """
    channel_zeroing_threshold = cfg.quantization.onnx_quant_parameters.ChannelZeroingThreshold if cfg.quantization.onnx_quant_parameters else 1e-7
    channel_zeroing_threshold = channel_zeroing_threshold if channel_zeroing_threshold is not None else 1e-7

    # Ensure the ONNX model has a model_path attribute
    if getattr(model, 'model_path', None) is None:
        raise ValueError('ONNX InferenceSession must have a model_path attribute for quantization.')
    # Check if the model is already quantized
    if model_is_quantized(model.model_path):
        print('[INFO]: The input ONNX model is already quantized! Returning the same model!')
        return model
    else:                
        # Under some conditions use external quantizer (AMD-quark) instead of onnx quantization tools.
        # It is the case for some specific quantization parameters combinations that are not supported by onnx quantization tools 
        # but are supported by AMD-quark...or the opposite 
        print(f"[INFO] : Running ONNX quantization on {model.model_path}")
        if use_external_quantizer:
            zero_non_significant_weights(input_path=opset_model, output_path=opset_model, threshold=channel_zeroing_threshold)
            quantized_model = external_quantization(cfg=cfg, qk_config=qk_config, opset_model=opset_model, data=data, output_dir=output_dir)
        else:
            quantized_model = quantize_onnx(quantization_samples=data, 
                                            model_path=opset_model, 
                                            configs=cfg,
                                            extra_options=extra_options
            )
            
    return quantized_model


def fold_and_save(model=None, output_dir: str=None, root_model_name: str=None):
    """
        Folds batch normalization layers into convolutional layers, saves the folded model, and evaluates its performance.
        Args:
            model: The model to be folded and evaluated (can be a TensorFlow Keras model or an ONNX Runtime InferenceSession).
            output_dir: Directory where the folded model will be saved.
            root_model_name: Base name for the folded model file (without extension).
        Returns:
            The folded model.
    """
    print("[INFO] : Folding batch normalization layers into convolutional layers...")

    tmp_models_dir = pathlib.Path(os.path.join(output_dir, 'auxiliary_models'))
    if not os.path.isdir(tmp_models_dir):
        os.makedirs(tmp_models_dir)
    if isinstance(model, tf.keras.Model):
        folded_model = fold_bn(model)
        folded_model_path = os.path.join(tmp_models_dir, root_model_name + '_folded.keras')
        folded_model.save(folded_model_path)
        model = folded_model
        setattr(model, 'model_path', folded_model_path)
    elif isinstance(model, onnxruntime.InferenceSession):
        model_flp = onnx.load(getattr(model, 'model_path'))
        folded_model = fold_batch_norm(model_flp)
        folded_model_path = os.path.join(tmp_models_dir, root_model_name + '_folded.onnx')
        onnx.save(folded_model, folded_model_path)
        model = onnxruntime.InferenceSession(folded_model.SerializeToString())
        setattr(model, 'model_path', folded_model_path)

    return model