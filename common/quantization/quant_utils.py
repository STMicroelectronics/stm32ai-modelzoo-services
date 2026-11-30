# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022-2023 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from xml.parsers.expat import model
import onnxruntime
from onnxruntime.quantization import QuantType, CalibrationMethod
import shutil, pathlib
import keras
import onnx
from onnx import numpy_helper
import os
import numpy as np
from omegaconf import DictConfig
import tensorflow
import math
# Import utility functions and modules
from common.utils import torch_dataset_to_np_array
from common.utils import log_to_file
from common.utils.cfg_utils import get_full_model_path

dict_types = {"Int16": QuantType.QInt16,
              "UInt16": QuantType.QUInt16,
              "Int8": QuantType.QInt8,
              "UInt8": QuantType.QUInt8,
              "Int4": QuantType.QInt4,
              "UInt4": QuantType.QUInt4
              }


def get_weights_activations_quant_type(cfg: DictConfig):
    """
        Converts bit_width type string in onnx type
        Inputs:
                cfg: dict of input parameters
        Returns:
                weight, activation type
    """

    # get Onnx type for weights and activations: Int4, Int8, Int16
    if cfg.quantization.onnx_quant_parameters:
        if cfg.quantization.onnx_quant_parameters.weightType:
            weight_type = dict_types[cfg.quantization.onnx_quant_parameters.weightType]
        else: weight_type = QuantType.QInt8
        if cfg.quantization.onnx_quant_parameters.activType:
            activation_type = dict_types[cfg.quantization.onnx_quant_parameters.activType]
        else: activation_type = QuantType.QInt8
    else:
        weight_type = QuantType.QInt8
        activation_type = QuantType.QInt8

    return weight_type, activation_type


def get_calibration_method(cfg: DictConfig):
    """
        Converts calibration method from string in onnx class type
        Inputs:
                cfg: dict of input parameters
        Returns:
                calibration_method
    """

    if cfg.quantization.onnx_quant_parameters:
        calibration_param = cfg.quantization.onnx_quant_parameters.calibrate_method
    else: calibration_param = None

    if calibration_param is None:
        calibration_method = CalibrationMethod.MinMax
    elif calibration_param == "MinMax":
        calibration_method = CalibrationMethod.MinMax
    elif calibration_param == "Entropy":
        calibration_method = CalibrationMethod.Entropy
    elif calibration_param == "Percentile":
            calibration_method = CalibrationMethod.Percentile
    else:
        raise ValueError(f"Unsupported calibration method: {calibration_param}. Review your config yaml file at section"
                         f"quantization_parameters. Only MinMax, Entropy or Percentile are supported so far.")

    return calibration_method


def update_bit_width(tensor_type: str = None, order: int = None, direction: str = None):
    """
        update the bit width order times, increasing or decreasing
        Inputs:
                tensor_type(str): Int4, UInt4, Int8, UInt8, Int16, or UInt16
                order (int): number of times we update the type in the specified way, must be 1 or 2
                direction (str): 'up' increase the bit width, 'down': decrease the bit_width

        Returns:
                updated_type (str): Int4, UInt4, Int8, UInt8, Int16, or UInt16
    """

    if tensor_type == 'Int4':
        if direction == 'down':
            return dict_types[tensor_type]
        else:
            if order == 1:
                return dict_types['Int8']
            if order >= 2:
                return dict_types['Int16']
    elif tensor_type == 'UInt4':
        if direction == 'down':
            return dict_types[tensor_type]
        else:
            if order == 1:
                return dict_types['UInt8']
            if order >= 2:
                return dict_types['UInt16']

    elif tensor_type == 'Int8':
        if direction == 'down':
            if order >= 1:
                return dict_types['Int4']
        else:
            if order >= 1:
                return dict_types['Int16']
    elif tensor_type == 'UInt8':
        if direction == 'down':
            if order >= 1:
                return dict_types['UInt4']
        else:
            if order >= 1:
                return dict_types['UInt16']

    elif tensor_type == 'Int16':
        if direction == 'down':
            if order == 1:
                return dict_types['Int8']
            if order >= 2:
                return dict_types['Int4']
        else:
            return dict_types[tensor_type]
    elif tensor_type == 'UInt16':
        if direction == 'down':
            if order == 1:
                return dict_types['UInt8']
            if order >= 2:
                return dict_types['UInt4']
        else:
            return dict_types[tensor_type]
    else:
        raise ValueError(f"Unsupported 'update_bit_width' function parameters. Check tensor_type = {tensor_type}, "
                         f"order = {order} and direction = {direction}")


def define_extra_options(cfg: dict = None, list_weights_tensors=None, list_activation_tensors=None, axis_list=None,
                         bit_width_w=None, bit_width_a=None):
    """
            Set ONNX quantizer extra options according to config file
            Inputs:
                    cfg (dict): dictionary of configuration parameters
                    list_weights_tensors (str): list of weights tensor names for which we want to override quantization
                                                parameters. If None, ignored
                    list_activation_tensors (str): list of activation tensor names for which we want to override
                                                quantization parameters. If None, ignored
                    bit_width_w (QuantType): QuantType.QInt16 or QuantType.QUInt16 or QuantType.QInt8 or QuantType.QUInt8,
                                            or QuantType.QInt4 or QuantType.QUInt4 for all weights
                    bit_width_a (QuantType): QuantType.QInt16 or QuantType.QUInt16 or QuantType.QInt8 or QuantType.QUInt8,
                                            or QuantType.QInt4 or QuantType.QUInt4 for all activations
            Returns:
                    a dictionary with all extra options set
    """

    extra_options = dict()

    # when variable is not defined in cfg, extra_options dict receives None. Therefore, Onnx uses its default values
    if cfg.quantization.onnx_extra_options:
        extra_options["WeightSymmetric"] = cfg.quantization.onnx_extra_options.WeightSymmetric \
            if cfg.quantization.onnx_extra_options.WeightSymmetric is not None else True
        extra_options["ActivationSymmetric"] = cfg.quantization.onnx_extra_options.ActivationSymmetric \
            if cfg.quantization.onnx_extra_options.ActivationSymmetric is not None else False
        extra_options["CalibMovingAverage"] = cfg.quantization.onnx_extra_options.CalibMovingAverage \
            if cfg.quantization.onnx_extra_options.CalibMovingAverage is not None else False
        extra_options["QuantizeBias"] = cfg.quantization.onnx_extra_options.QuantizeBias \
            if cfg.quantization.onnx_extra_options.QuantizeBias is not None else True
        extra_options["SmoothQuant"] = cfg.quantization.onnx_extra_options.SmoothQuant \
            if cfg.quantization.onnx_extra_options.SmoothQuant is not None else False
        extra_options["SmoothQuantAlpha"] = cfg.quantization.onnx_extra_options.SmoothQuantAlpha \
            if cfg.quantization.onnx_extra_options.SmoothQuantAlpha is not None else 0.5
        extra_options["SmoothQuantFolding"] = cfg.quantization.onnx_extra_options.SmoothQuantFolding \
            if cfg.quantization.onnx_extra_options.SmoothQuantFolding is not None else True
        # Quark defaults are resolved in set_qk_config; explicit overrides take precedence.
        if cfg.quantization.onnx_extra_options.ConvertBNToConv is not None:
            extra_options["ConvertBNToConv"] = bool(cfg.quantization.onnx_extra_options.ConvertBNToConv)
        # Quark only; the default depends on EnableQuarkPatches.
        if getattr(cfg.quantization.onnx_extra_options, "AlignSlice", None) is not None:
            extra_options["AlignSlice"] = bool(cfg.quantization.onnx_extra_options.AlignSlice)
        for name in ("EnableQuarkPatches", "FoldBatchNormAfterConcat", "ConvertFP16ToFP32", "CalibrateBiasClipping", "AlignConcat"):
            value = getattr(cfg.quantization.onnx_extra_options, name, None)
            if value is not None:
                extra_options[name] = bool(value)
        # ####### BEGIN ACCUMULATOR RANGE #######
        value = getattr(cfg.quantization.onnx_extra_options, "AccumulatorRange", None)
        if value is not None:
            extra_options["AccumulatorRange"] = bool(value)
        # ####### END ACCUMULATOR RANGE #######
    else:
        extra_options["WeightSymmetric"] = True
        extra_options["ActivationSymmetric"] = False
        extra_options["CalibMovingAverage"] = False
        extra_options["QuantizeBias"] = True
        extra_options["SmoothQuant"] = False
        extra_options["SmoothQuantAlpha"] = 0.5
        extra_options["SmoothQuantFolding"] = True

    extra_options["TensorQuantOverrides"] = {}

    # Percentile calibration needs an explicit percentile value (onnxruntime default is 99.999).
    # Harmless to set even when a different calibrate_method is used, since onnxruntime's
    # MinMax/Entropy calibrators simply ignore this extra_options key.
    if cfg.quantization.onnx_quant_parameters and cfg.quantization.onnx_quant_parameters.calibrate_percentile:
        extra_options["percentile"] = cfg.quantization.onnx_quant_parameters.calibrate_percentile

    # Code for setting a specific bit_width for some weights tensor.
    # if we want to keep per-channel quantization we need to add "axis" field for the weights
    if list_weights_tensors:
        for idx, e in enumerate(list_weights_tensors):
            extra_options["TensorQuantOverrides"][e] = [{'quant_type': bit_width_w}]
            if cfg.quantization.granularity == 'per_channel':
                extra_options["TensorQuantOverrides"][e][0]["axis"] = axis_list[idx]

    # Code for setting a specific bit_width for some activations tensors
    if list_activation_tensors:
        for e in list_activation_tensors:
            extra_options["TensorQuantOverrides"][e] = [{'quant_type': bit_width_a}]

    # case where overrides would be specified in the yaml
    # we consider quant_type is mandatory, scale and offset optional. We don't support (yet?) scale and offset
    # per channel but that would be very impractical to write the full list in the yaml. Per-tensor is ok

    if not list_weights_tensors and not list_activation_tensors:
        list_override_tensor = []
        if cfg.quantization.onnx_extra_options:
            if cfg.quantization.onnx_extra_options.weights_tensor_override:
                list_override_tensor = cfg.quantization.onnx_extra_options.weights_tensor_override
            if cfg.quantization.onnx_extra_options.activations_tensor_override:
                list_override_tensor = list_override_tensor + cfg.quantization.onnx_extra_options.activations_tensor_override

        if list_override_tensor:
            for idx, t in enumerate(list_override_tensor):
                # conversion string to type and zero point to int, and scale to np.array float32 as required by ONNX
                t[1].quant_type = dict_types[t[1].quant_type]
                if t[1].zero_point is not None: t[1].zero_point = np.array(t[1].zero_point)
                if t[1].scale is not None: t[1].scale = np.array(t[1].scale, dtype=np.float32)
                extra_options["TensorQuantOverrides"][t[0]] = [dict(t[1])]

    return extra_options


def count_weights(onnx_model_path_quant, w_tensor_name: str = None):
    """
        Count weights that are in 4 bits and weights that are in 8 bits and output the ratio

        Args:
            onnx_model_path_quant: the ONNX quantized model path
            w_tensor_name (str): name of any tensor that has weights

        Returns:
            nb_weights_4bits, nb_weights_8bits, total_count_weights
        """
    nb_weights_4bits = nb_weights_8bits = total_count_weights = 0
    w_values_t_names = [w + '_quantized' for w in w_tensor_name]  # extension needed to get the weights values
    model_quant = onnx.load(onnx_model_path_quant)

    initializers = [initializer for initializer in model_quant.graph.initializer if initializer.name in w_values_t_names]

    for initializer in initializers:
        tensor_values = numpy_helper.to_array(initializer)
        n_weights = tensor_values.size
        total_count_weights += n_weights
        # since np.int4 does not exist we identify 4 bits tensors by the dynamic range having in mind that 4 bits
        # means 16 integers
        dyn_range = int(tensor_values.max()) - int(tensor_values.min())
        if dyn_range <= 15:  # 4 bits
            nb_weights_4bits += n_weights
        elif tensor_values.dtype == np.int8:
            nb_weights_8bits += n_weights
        
    return nb_weights_4bits, nb_weights_8bits, total_count_weights

def count_activations(onnx_model_path_quant, a_tensor_name: str = None):
    """
        Count activation that are in 16bits and 8bits and output the ratio

        Args:
            onnx_model_path_quant: the ONNX quantized model path
            a_tensor_name (str): name of any activation tensor

        Returns:
            nb_act_16bits, nb_act_8bits, total_count_act
        """
    
    act_card = dict()
    nb_act_16bits = nb_act_8bits = total_count_act = 0

    model_quant = onnx.load(onnx_model_path_quant)
    graph = model_quant.graph
    a_values_t_names = [a + '_zero_point' for a in a_tensor_name]
    all_tensors_info_list = list(graph.value_info) + list(graph.input) + list(graph.output)

    initializers = [initializer for initializer in model_quant.graph.initializer if initializer.name in a_values_t_names]
    # there could be less initializers than a_values_t_names, because some initializers may be shared between several activations
    # like for example with layer Reshape, Squeeze...that does require reqauntization and thus may use same initializer

    for initializer in initializers:
        tensor_values = numpy_helper.to_array(initializer)
        type_act = tensor_values.dtype
        act_card[initializer.name.removesuffix('_zero_point')] = dict(type = type_act, nb_elements = None)

    for act_name in a_tensor_name:
        for tensor in all_tensors_info_list:
            if tensor.name == act_name:
                t = tensor.type.tensor_type
                shape = [d.dim_value if d.HasField("dim_value") else None for d in t.shape.dim]
                shape = [x for x in shape if x is not None]
                act_nb_elem = math.prod(shape)
                if act_name in act_card:
                    act_card[act_name]["nb_elements"] = act_nb_elem
                    if act_card[act_name]["type"] in ['int8', 'uint8']:
                        nb_act_8bits += act_nb_elem
                    elif act_card[act_name]["type"] in ['int16', 'uint16']:
                        nb_act_16bits += act_nb_elem
                    else:
                        raise ValueError(f"Unsupported activation bit-width: {act_card[act_name]['type']}. Only 8-bits and 16-bits activations"
                                         f"are supported at this stage.")
                        
    total_count_act = nb_act_16bits + nb_act_8bits

    return nb_act_16bits, nb_act_8bits, total_count_act

def weights_based_layer_ranking(model, extension: str = None):
    """
        Count weights (not bias) per layer in a Keras or onnx model

        Args:
            model: the keras or onnx model
            extension (str): model backend, expected 'onnx' or 'keras'

        Returns:
            list of layer name and weight number after ranking
        """

    layer_params = []
    if extension == 'keras':
        for layer in model.layers:
            if hasattr(layer, "kernel"):  # Only include layers with weights
                num_params = layer.get_weights()[0].size
                layer_params.append((layer.name, num_params))
    elif extension == 'onnx':
        initializers = {init.name: init for init in model.graph.initializer}
        for node in model.graph.node:
            if node.op_type in ['Conv', 'ConvTranspose', 'Gemm', 'MatMul']:  # there are weights
                initializer = initializers[node.input[1]]
                num_params = int(np.prod(list(initializer.dims)))
                layer_params.append((initializer.name, num_params))

    # Sort by number of parameters in descending order
    layer_params_ranked = sorted(layer_params, key=lambda x: x[1], reverse=True)

    return layer_params_ranked
    

def _get_initializer_tensor(model, name: str = None):
    """
        Report weights (not bias) corresponding to tensor 'name' if exists, in an onnx model

        Args:
            model: the onnx model
            name (str): tensor name

        Returns: weight tensor values

    """
    for tensor in model.graph.initializer:
        if tensor.name == name:
            return onnx.numpy_helper.to_array(tensor)
    return None


def _onnx_node_identity_card(model, node):
    """
        Returns a list with node characteristic in order to make a ranking later-on

        Args:
            model: the onnx model
            node: node under consideration

        Returns:
            list of node characteristics
    """

    node_card_list = []
    group = 1

    if node.op_type == "Conv":
        for attr in node.attribute:
            if attr.name == "group":
                group = attr.i
                break
        weight_name = node.input[1]
        weight = _get_initializer_tensor(model, weight_name)
        
        # onnx 'Conv2d' weight expected shape: [out_channels, in_channels_per_group, kH, kW]
        # while a convolution with 1-D kernel (e.g., [out_channels, in_channels_per_group, kW]) has no kH dimension
        if len(weight.shape) == 3:
            out_channels, in_channels_per_group, kW = weight.shape
            kH = 1
        elif len(weight.shape) == 4:
            out_channels, in_channels_per_group, kH, kW = weight.shape
        else:
            raise ValueError(f"Unsupported weight shape (>4) for {weight_name}: shape = {weight.shape}")
        # compute total number of parameters and number of parameters per scale
        nparams = int(np.prod([out_channels, in_channels_per_group, kH, kW]))
        params_per_scale = int(np.prod([in_channels_per_group, kH, kW]))
        
        # For depthwise, we expect in_channels_per_group == 1 and group == in_channels == out_channels
        if in_channels_per_group == 1 and group == out_channels:
            layer_type = 0  # DW
        else:
            layer_type = 1  # Conv2D
        node_card_list = [node.name, layer_type, nparams, params_per_scale]
    elif node.op_type in ["Gemm", "MatMul"]:
        weight_name = node.input[1]
        weight = _get_initializer_tensor(model, weight_name)
        # There is a possibility that MatMul works with 2 tensors none of them being of type 'initializer' so with no weights
        # in this case we report an empty list
        if weight is not None:
            out_channels, in_channels = weight.shape
            nparams = out_channels * in_channels
            params_per_scale = out_channels
            node_card_list = [node.name, 2, nparams, params_per_scale]
        else:
            node_card_list = []

    return node_card_list


def _keras_layer_identity_card(layer):
    """
        Returns a list with node characteristic in order to make a ranking later-on

        Args:
            layer: layer under consideration

        Returns:
            list of layers characteristics
    """
    layer_card_list = []
    
    if hasattr(layer, "kernel"):  # Only include layers with weights
        weight = layer.get_weights()[0]
        nparams = weight.size
        if isinstance(layer, tensorflow.keras.layers.DepthwiseConv2D):
            layer_type = 0  # DW
            kH, kW, in_ch, depth_mult = weight.shape
            params_per_scale = kH * kW
        elif isinstance(layer, tensorflow.keras.layers.Conv2D):
            layer_type = 1  # Conv2D
            kH, kW, in_ch, out_ch = weight.shape
            params_per_scale = int(np.prod([kH, kW, in_ch]))
        elif isinstance(layer, tensorflow.keras.layers.Dense):
            layer_type = 2  # Dense
            in_dim, out_dim = weight.shape
            params_per_scale = out_dim

        layer_card_list = [layer.name, layer_type, nparams, params_per_scale]
    
    return layer_card_list


def composite_score_layer_ranking(model, extension: str = None):
    """
        Count weights (not bias) per layer in a Keras model

        Args:
            model: the model either onnx or keras
            extension: model backend, expected 'onnx' or 'keras'

        Returns:
            list of layer names ranked
        """

    layer_params = []

    if extension == '.keras':
        for layer in model.layers:
            layer_card_list = _keras_layer_identity_card(layer)
            if layer_card_list:
                layer_params.append(layer_card_list)
    elif extension == '.onnx':
        for node in model.graph.node:
            node_card_list = _onnx_node_identity_card(model, node)
            if node_card_list:
                layer_params.append(node_card_list)

    # Ranking of layers for mixed precision w4w8 quantization
    layer_params_ranked = sorted(layer_params, key=lambda x: (x[2], -x[3], x[0]), reverse=True)

    return layer_params_ranked


def is_depthwise_output(model, t_name):
    """
        Check if a tensor is output of a depthwise layer in an onnx model

        Args:
            model: the onnx model
            t_name: tensor name
        Returns:
            True if the tensor is output of a depthwise layer, False otherwise
    """
    for node in model.graph.node:
        if node.op_type == "Conv" and t_name in node.output:
            group = 0
            for attr in node.attribute:
                if attr.name == "group":
                    group = attr.i
                    break
            if group > 1:
                return True
    return False


def activation_ranking(onnx_model_path_quant, act_names_8bits, act_names_16bits, act_SNR_8bits, act_SNR_16bits): 
    """
        Keep only layer in/out names that actually have quantization parameters
        Testing that a zero_point tensor exists is sufficient

        Args:
            onnx_model_path_quant: the ONNX quantized model path
            act_names_8bits: list of layers in/out tensors for 8-bit quantization
            act_names_16bits: list of layers in/out tensors for 16-bit quantization
            act_SNR_8bits: corresponding SNR for 8-bit quantization
            act_SNR_16bits: corresponding SNR for 16-bit quantization

        Returns:
            act_ranked: ranked (w.r.t some criteria) activations. Higher scores are prio to pass in 16bits
    """ 

    act_ranked = dict()

    model_quant = onnx.load(onnx_model_path_quant)
    graph = model_quant.graph
    output_tensor = list(graph.output)
    output_tensor_names = [o.name for o in output_tensor]

    for n_idx, n in enumerate(act_names_16bits):
        if n not in act_names_8bits:
            print(f"Unexpected issue with activations SNR. Some activation is missing SNR value for 8-bit or 16-bit quantization: {n}.") 
        else:
            for m_idx, m in enumerate(act_names_8bits):
                if n == m:
                    criteria = 2*act_SNR_16bits[n_idx] - act_SNR_8bits[m_idx]
                    act_ranked[n] = {"SNR_8bits": act_SNR_8bits[m_idx], "SNR_16bits": act_SNR_16bits[n_idx], "criteria": criteria}
                    break
    # ranked from smallest to highest criteria
    act_ranked = sorted(act_ranked.items(), key=lambda item: item[1]["criteria"]) # reverse=True)
    
    # put output tensor at the beginning of the list to pass it in 16bits and thus to increase accuracy at low cost in terms of memory.
    # Output tensor (directly linked to the final accuracy) seems to be sensitive in particular when AdaQuant is used. 
    # This is a heuristic that seems to be relevant in most cases but of course not guaranteed.
    act_ranked_sorted = act_ranked
    n_perm = 0

    for a in act_ranked:
        t_name = a[0]
        if is_depthwise_output(model_quant, t_name):
            act_ranked_sorted.remove(a)
            act_ranked_sorted.insert(0, a)
            n_perm += 1

    for a in act_ranked:
        t_name = a[0]
        if t_name in output_tensor_names:
            act_ranked_sorted.remove(a)
            act_ranked_sorted.insert(0, a)
            n_perm += 1

    act_ranked_sorted = act_ranked_sorted[:n_perm] + sorted(act_ranked_sorted[n_perm:], key=lambda item: item[1]["criteria"], reverse=True)

    return act_ranked_sorted


def inspect_dataloader(cfg: DictConfig, quantization_ds):
    """
    Generate inspection dataloader for inspection metrics
    Inputs:
        cfg: configuration dictionary
        quantization_ds: quantization dataset
    Returns:
        inspection dataloader
    """

    if cfg.quantization.iterative_quant_parameters:
        inspection_split = cfg.quantization.iterative_quant_parameters.inspection_split
    else: inspection_split = 1.0
    inspection_split = inspection_split if inspection_split is not None else 1.0

    if quantization_ds:
        inspection_split = int(len(quantization_ds) * inspection_split)
        inspection_split = max(1, inspection_split)  # Ensure at least one sample is used for inspection
    else: 
        raise ValueError(f"Error: Quantization dataset undefined: please check your config file. ")
    
    if cfg.model.framework == "torch":
        inspect_ds, _ = torch_dataset_to_np_array(quantization_ds, nchw=False, labels_included=False)
        inspect_ds = inspect_ds[:inspection_split]
    else:
        inspect_ds = quantization_ds.take(inspection_split)

    return inspect_ds


def step_values_list_generator(w_tensor_names):
    """
    Generate a list of step values for mixed precision quantization search loop based on the total number of weights tensors.
    Args:
        w_tensor_names: List of weight tensor names in the model.
    Returns:
        A list of step values for the mixed precision quantization search loop."""
    total_nb_weights_tensors = len(w_tensor_names)
    step_values_list = [np.round(total_nb_weights_tensors / pow(2, i+1)) for i in range(int(np.round(np.log2(total_nb_weights_tensors))))]
    step_values_list = [int(i) for i in step_values_list]

    # sum of the steps should be equal to total_nb_weights_tensors to cover all the weights tensor list
    while np.sum(step_values_list) < total_nb_weights_tensors:
        step_values_list.append(1)

    return step_values_list

def save_mixed_precision_model(q_mode: str=None, quantized_model=None, w4_ratio=None, w8_ratio=None, a8_ratio=None, a16_ratio=None, metric_value=None, 
                               metric_name: str=None, out_model_name: str=None, output_dir: str=None):
    """
        Save the quantized model with a name that includes the ratios of weights and activations in different bit-widths, as well as the evaluation metric.
        Args:
            q_mode: the quantization mode (e.g., 'full_auto_w4w8a8' or 'full_auto_w8a8a16')
            quantized_model: the quantized model to save
            w4_ratio: ratio of weights in 4 bits
            w8_ratio: ratio of weights in 8 bits
            a8_ratio: ratio of activations in 8 bits
            a16_ratio: ratio of activations in 16 bits
            metric_value: the evaluation metric value (e.g., accuracy)
            metric_name: the name of the evaluation metric (e.g., "acc", "mAp", etc.)
            out_model_name: the root name for the output model file
            output_dir: the directory where the quantized model will be saved

    """
    if q_mode == 'full_auto_w4w8a8':
        new_path_suffix = '_w4_{}%_w8_{}%_a8_100%_{}_{:.2f}.onnx'.format(w4_ratio, w8_ratio, metric_name, metric_value)
    elif q_mode == 'full_auto_w8a8a16':
        new_path_suffix = '_w8_100%_a8_{}%_a16_{}%_{}_{:.2f}.onnx'.format(a8_ratio, a16_ratio, metric_name, metric_value)
    
    out_file_name = out_model_name + new_path_suffix
    mixed_qt_model_path = os.path.join(output_dir, 'auxiliary_models', out_file_name)
    shutil.copy(quantized_model.model_path, mixed_qt_model_path)


def get_quantized_model_path(cfg: DictConfig, model=None, output_dir: str=None):
    """
        Get the name of the quantized model based on the configuration, model, and output directory.
        Args:
            cfg: The configuration object containing quantization settings.
            model: The model object to be quantized.
            output_dir: The directory where the quantized model will be saved.
        Returns:
            The path to the quantized model file, the root model name, the common suffix, and the file extension.
    """
    # root model name
    input_model_name = getattr(model, 'model_path')
    extension = pathlib.Path(input_model_name).suffix  #.keras or .onnx
    input_model_name = os.path.split(input_model_name)[1]
    root_model_name = input_model_name.split(extension)[0]

    # name for saving output files
    common_suffix = '_qdq'

    if cfg.quantization.onnx_extra_options:
        if cfg.quantization.onnx_extra_options.SmoothQuant and cfg.quantization.onnx_extra_options.SmoothQuantAlpha:
            common_suffix += '_squant' + str(cfg.quantization.onnx_extra_options.SmoothQuantAlpha)

    full_filename = root_model_name + common_suffix #+ '.onnx'
    tmp_models_dir = pathlib.Path(os.path.join(output_dir, 'auxiliary_models'))
    if not os.path.isdir(tmp_models_dir):
        os.makedirs(tmp_models_dir)
    path_model = os.path.join(tmp_models_dir, full_filename)
    return path_model, root_model_name, common_suffix, extension


def log_for_debug(cfg: DictConfig, q_mode: str=None, output_dir: str=None, layer_rank: list=None):
    """
        Log a message to a file for debugging purposes.
        Args:
            cfg: The configuration object containing quantization settings.
            q_mode: the quantization mode (e.g., 'full_auto_w4w8a8' or 'full_auto_w8a8a16')
            layer_rank: List of tensors (weights or activations) ranked by their composite score for quantization sensitivity.
            output_dir: The directory where the log file will be saved.
    """
    if not layer_rank:
        # only saves the quantization parameters in the log file without the layer ranking info
        if cfg.quantization.granularity:
            log_to_file(output_dir, f"Quantization granularity: {cfg.quantization.granularity}")
        else:
            log_to_file(output_dir, f"Quantization granularity: per-channel")
        if cfg.quantization.onnx_quant_parameters:
            log_to_file(output_dir, f"Quantization parameters: {cfg.quantization.onnx_quant_parameters}")
        if cfg.quantization.onnx_extra_options:
            log_to_file(output_dir, f"Quantization extra options: {cfg.quantization.onnx_extra_options}")
        if cfg.quantization.iterative_quant_parameters:
            log_to_file(output_dir, f"Iterative quantization parameters: {cfg.quantization.iterative_quant_parameters}")
    elif q_mode == 'full_auto_w4w8a8':
        # saves layer ranking info in the log file for debugging purposes
        log_to_file(output_dir, f"\nModel layers scores (layer name, layer type, number of weights, number of weights "
                                f"per output scale):")
        for layer in layer_rank:
            log_to_file(output_dir, f"{layer[0]}: {layer[1]:.4f}, {layer[2]:.4f}, {layer[3]:.4f}")
    elif q_mode == 'full_auto_w8a8a16':
        # saves layer ranking info in the log file for debugging purposes
        log_to_file(output_dir, f"\nModel quantized activations scores (tensor name, SNR 8bits (dB), SNR 16bits (dB), criteria) ")
        for layer in layer_rank:
            log_to_file(output_dir, f"{layer[0]}: {layer[1]['SNR_8bits']:.3f}, {layer[1]['SNR_16bits']:.3f}, {layer[1]['criteria']:.3f} ")


def select_and_save_mixed_precision_model(cfg: DictConfig, q_mode: str=None, output_dir: str=None):
    """
    Selects and saves a mixed precision model based on the given ratios and metrics. Baseline function
    that can be used for any use case, as long as the naming convention of the quantized models during the search loop is respected,
    and that the ratios and metric values are included in the model name as expected. 
    The function selects the best model according to the best ratio and metric value among the quantization attempts performed 
    during the search process, and saves it with a name agreed by convention in the output directory.

    Args:
        cfg: The configuration object containing quantization settings.
        q_mode: the quantization mode (e.g., 'full_auto_w4w8a8' or 'full_auto_w8a8a16')
        output_dir: The directory where the selected mixed precision model will be saved. 
    Returns:
        The path of the selected mixed precision model file.          
    """
    directory = os.path.join(output_dir, 'auxiliary_models')
    file_names = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]

    file_names_w4 = [f for f in file_names if '_w4_' in f]
    file_names_a16 = [f for f in file_names if '_a16_' in f]

    if q_mode == 'full_auto_w4w8a8':
        w4_ratios = [f.split('_w4_')[1].split('%')[0] for f in file_names_w4]
        max_w4_ratios = max(w4_ratios, key=lambda x: float(x))  
        selected_model_path = [f for f in file_names_w4 if f"_w4_{max_w4_ratios}%" in f][0] 
    elif q_mode == 'full_auto_w8a8a16':
        a16_ratios = [f.split('_a16_')[1].split('%')[0] for f in file_names_a16]
        min_a16_ratios = min(a16_ratios, key=lambda x: float(x))  
        selected_model_path = [f for f in file_names_a16 if f"_a16_{min_a16_ratios}%" in f][0]

    selected_model_path = os.path.join(directory, selected_model_path)
    target_path = get_full_model_path(cfg=cfg, output_extension="onnx", action="quantization")
    shutil.copy(selected_model_path, target_path)
    
    return selected_model_path, target_path

def quant_optimization(input_model, export_dir):
    """
    Perform ONNX model optimization using ONNX Runtime.

    Args:
        input_model (str): Path to the input ONNX model.
        export_dir (str): Directory to save the optimized model.

    Returns:
        str: Path to the optimized ONNX model.
    """
    sess_option = onnxruntime.SessionOptions()
    opt_model_path = os.path.join(export_dir, "optimized_model.onnx")
    sess_option.optimized_model_filepath = opt_model_path
    sess_option.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
    sess = onnxruntime.InferenceSession(input_model, sess_option, providers=["CPUExecutionProvider"])
    del sess
    return opt_model_path
