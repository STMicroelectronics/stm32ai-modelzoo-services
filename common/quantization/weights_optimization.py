# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022-2023 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper


def get_initializer_dict(model: onnx.ModelProto):
    """
        Args:
            model (onnx.ModelProto): The ONNX model.
        Returns:
            dict: A dictionary mapping initializer names to their corresponding TensorProto objects.
    """
    return {init.name: init for init in model.graph.initializer}


def get_attribute_int(node, attr_name, default_value):
    """
        Args:
            node (onnx.NodeProto): The ONNX node.
            attr_name (str): The name of the attribute to retrieve.
            default_value (int): The default value to return if the attribute is not found.
        Returns:
            int: The integer value of the specified attribute from the node. If the attribute is not found, 
            returns the default value.
    """
    for attr in node.attribute:
        if attr.name == attr_name:
            return attr.i
    return default_value


def replace_initializer(model: onnx.ModelProto, tensor_name: str, new_array: np.ndarray):
    """
        Replaces the initializer with the given name in the model with a new array.
        Raises a KeyError if the initializer is not found.
        Args:
            model (onnx.ModelProto): The ONNX model.
            tensor_name (str): The name of the initializer to replace.
            new_array (np.ndarray): The new array to replace the initializer with.
        
    """
    for idx, init in enumerate(model.graph.initializer):
        if init.name == tensor_name:
            new_init = numpy_helper.from_array(new_array, tensor_name)
            model.graph.initializer.remove(init)
            model.graph.initializer.insert(idx, new_init)
            return
    raise KeyError(f"Initializer '{tensor_name}' not found")


def is_depthwise_conv(weight_array: np.ndarray, group: int) -> bool:
    """
        Determines if a convolution is depthwise based on its weight array and group parameter.
        For ONNX depthwise convolution:
            - Convolution
            - group > 1
            - weight shape [M, C/group, kH, kW]
            - for depthwise usually C/group = 1
        Args:
            weight_array (np.ndarray): The weight array of the convolution.
            group (int): The group parameter of the convolution.
        Returns:
            bool: True if the convolution is depthwise, False otherwise.
    
    """
    return weight_array.ndim >= 3 and group > 1 and weight_array.shape[1] == 1


def should_zero_output_channel(channel_weights: np.ndarray, threshold: float) -> bool:
    """
        Determines if an output channel should be zeroed based on its weights and a threshold.
        Args:
            channel_weights (np.ndarray): The weights of the output channel.
            threshold (float): The threshold below which the channel should be zeroed.
        Returns:
            bool: True if the maximum absolute weight of the channel is below the threshold, False otherwise.
    """
    return np.max(np.abs(channel_weights)) < threshold


def zero_conv_weights_per_output_channel(weights: np.ndarray, threshold: float):
    """
        Zeros out output channels of a convolution weight tensor based on a threshold.
        Args:
            weights (np.ndarray): The convolution weight tensor of shape [out_channels, in_channels_per_group, kH, kW].
            threshold (float): The threshold below which output channels should be zeroed.
        Returns:
            Tuple[np.ndarray, np.ndarray]: A tuple containing the zeroed weight tensor and a boolean mask indicating which channels were zeroed.
    """
    zeroed = weights.copy()
    out_channels = zeroed.shape[0]
    zeroed_mask = np.zeros(out_channels, dtype=bool)

    for oc in range(out_channels):
        channel_weights = zeroed[oc]
        if should_zero_output_channel(channel_weights, threshold):
            zeroed[oc] = 0
            zeroed_mask[oc] = True

    return zeroed, zeroed_mask


def zero_non_significant_weights(input_path: str, output_path: str, threshold: float):
    """
        Zeros out non-significant weights in convolution layers of an ONNX model based on a threshold.
        Args:
            input_path (str): The path to the input ONNX model.
            output_path (str): The path to save the modified ONNX model.
            threshold (float): The threshold below which output channels should be zeroed.
    """
    model = onnx.load(input_path)
    initializer_dict = get_initializer_dict(model)

    total_conv_layers = 0
    total_output_channels = 0
    total_zeroed_channels = 0

    for node in model.graph.node:
        if node.op_type != "Conv":
            continue

        if len(node.input) < 2:
            print(f"[Channel Zeroing] Conv node '{node.name}' has no weight input")
            continue

        weight_name = node.input[1]
        weight_init = initializer_dict.get(weight_name)

        if weight_init is None:
            print(f"[Channel Zeroing] Conv node '{node.name or node.output[0]}' has non-constant weights")
            continue

        weights = numpy_helper.to_array(weight_init)

        if weights.ndim != 4:
            print(
                f"[Channel Zeroing] Conv node '{node.name or node.output[0]}' "
                f"has unsupported weight rank: {weights.ndim}, expected 4"
            )
            continue

        group = get_attribute_int(node, "group", 1)

        zeroed_weights, zeroed_mask = zero_conv_weights_per_output_channel(weights, threshold)
        zeroed_count = int(np.sum(zeroed_mask))
        out_ch = weights.shape[0]

        replace_initializer(model, weight_name, zeroed_weights)

        layer_type = "DepthwiseConv2D" if is_depthwise_conv(weights, group) else "Conv2D"

        if zeroed_count > 0:
            print(
                f"[Channel Zeroing] {layer_type} '{node.name or node.output[0]}': "
                f"zeroed {zeroed_count}/{out_ch} output channels"
            )

        total_conv_layers += 1
        total_output_channels += out_ch
        total_zeroed_channels += zeroed_count

        initializer_dict = get_initializer_dict(model)

    onnx.checker.check_model(model)
    onnx.save(model, output_path)

    # Debug summary
    print("\n=== Channel Zeroing Summary ===")
    print(f"Processed Conv layers      : {total_conv_layers}")
    print(f"Checked output channels    : {total_output_channels}")
    print(f"Zeroed output channels     : {total_zeroed_channels}")
    print(f"Saved zeroed model to      : {output_path}")