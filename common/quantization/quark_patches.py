# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Quark optimizer monkey-patches for ONNX quantization.

This module centralizes compatibility adjustments for Quark / onnxslim limitations
and missing features, including rank-aware graph transformations and int32 bias-range handling.

`EnableQuarkPatches` gates compatibility corrections. `quark_patches` restores
original classes afterwards. Optional transformations have individual flags.
"""

from __future__ import annotations

from contextlib import contextmanager
from math import sqrt
from threading import RLock
import numpy as np
import onnx
from onnxruntime.quantization.onnx_model import ONNXModel
from onnxruntime.quantization.quant_utils import find_by_name
from quark.onnx.quantization.quant_utils import check_reduce_mean_condition
#from quark.shares.utils.log import ScreenLogger
from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

_PATCH_LOCK = RLock()


@contextmanager
def quark_patches(extra_options, data=None):
    """Scope repository patches to one quantization, restoring third-party classes even on failure."""
    from quark.onnx.optimizations.optimize import Optimizer
    from quark.onnx.quantizers.qdq_quantizer import BaseExtendedQDQQuantizer

    options = extra_options or {}
    patches_enabled = options.get("EnableQuarkPatches", False)
    # ####### BEGIN ACCUMULATOR RANGE #######
    accumulator_enabled = options.get("AccumulatorRange", False)
    # ####### END ACCUMULATOR RANGE #######
    with _PATCH_LOCK:
        if not patches_enabled and not accumulator_enabled:
            yield
            return
        classes = [Optimizer, BaseExtendedQDQQuantizer]
        if patches_enabled:
            try:
                from onnxslim.core.shape_inference.standard_ops.tensor.slice import SliceHandler
            except ImportError:
                logger.warning("onnxslim is unavailable; its Slice shape-inference fix is not installed.")
            else:
                classes.append(SliceHandler)
        # ####### BEGIN ACCUMULATOR RANGE #######
        if accumulator_enabled:
            from quark.onnx.postprocess import postproc

            classes.append(postproc)  # restored like the classes
        # ####### END ACCUMULATOR RANGE #######
        saved = [(cls, dict(vars(cls))) for cls in classes]
        try:
            if patches_enabled:
                _patch_fold_batch_norm_after_concat(Optimizer)
                _patch_fold_batch_norm(Optimizer)
                _patch_convert_reduce_mean_to_global_avg_pool(Optimizer)
                _patch_split_large_kernel_pool(Optimizer)
                _patch_convert_bn_to_conv(Optimizer)
                _patch_onnxslim_slice_shape_data()
                _patch_align_slice(BaseExtendedQDQQuantizer)
            _patch_limit_weight_scale_for_int32_bias(BaseExtendedQDQQuantizer)
            if patches_enabled:
                Optimizer._fold_bn_after_concat = options.get("FoldBatchNormAfterConcat", False)
            BaseExtendedQDQQuantizer._limit_weight_scale = patches_enabled
            BaseExtendedQDQQuantizer._calibrate_bias_clipping = patches_enabled and options.get("CalibrateBiasClipping", True)
            samples = getattr(data, "data_list", None)
            input_name = getattr(data, "input_name", None)
            BaseExtendedQDQQuantizer._scale_calibration = (
                (samples, input_name)
                if samples is not None and len(samples) and input_name and not getattr(data, "is_fake_data", False)
                else None
            )
            if BaseExtendedQDQQuantizer._calibrate_bias_clipping and BaseExtendedQDQQuantizer._scale_calibration is None:
                logger.warning(
                    "CalibrateBiasClipping requested without representative calibration data "
                    "(missing, empty, synthetic, or without an input name); using analytical bias bounds."
                )
            # ####### BEGIN ACCUMULATOR RANGE #######
            if accumulator_enabled:
                from .accumulator_range import accumulator_calibration_samples, install_pre_algorithm_correction

                # Corrects Quark's QDQ model before AdaQuant, which then learns on the final scales.
                install_pre_algorithm_correction(postproc, *accumulator_calibration_samples(data))
            # ####### END ACCUMULATOR RANGE #######
            yield
        finally:
            for cls, previous in reversed(saved):
                for name in set(vars(cls)) - previous.keys():
                    delattr(cls, name)
                for name, value in previous.items():
                    if vars(cls).get(name) is not value:
                        setattr(cls, name, value)


def _patch_fold_batch_norm_after_concat(optimizer_cls):
    """
    Monkey-patch Quark's Optimizer.fold_batch_norm_after_concat to correctly
    fold BatchNorm into Conv, ungrouped ConvTranspose and Gemm branches.

    Root cause of the Conv1D limitation in Quark's original implementation:
        bn_weight = multiplier.reshape(len(multiplier), 1, 1, 1)  # always 4D

    Broadcasting this multiplier against rank-3 Conv1D weights introduces an
    extra dimension instead of scaling only their output channels. Writing the
    resulting rank-4 weights back to ONNX causes a rank mismatch in calibration.
    The exact expanded shape depends on the weight dimensions.

    Fix: derive the multiplier shape from target_weight.ndim:
      - Conv1D [out, in, k]             -> [out, 1, 1]
      - Conv2D [out, in, kH, kW]        -> [out, 1, 1, 1] (unchanged)
      - ConvTranspose1D [in, out, k]    -> [1, out, 1]
      - ConvTranspose2D [in, out, kH, kW] -> [1, out, 1, 1]
    Grouped ConvTranspose remains unsupported.

    Additional corrections relative to the original folding implementation:
      - Gemm scales rows for transB=1 and columns for transB=0, including
        non-square weights; incorporate its bias beta coefficient, then set
        beta=1 while preserving alpha and the transpose attributes.
      - Use the ONNX epsilon default of 1e-5, not 1e-10.
      - Slice BN parameters in Concat input order and use each branch's own
        operator type/channel count, including missing or broadcast Gemm bias.
      - Validate all branches before modification; fold only channel-axis
        Concat and inference BN with compatible constant parameters.
      - Skip shared/exposed producer outputs and copy shared/exposed constants
        instead of changing parameters used elsewhere.

    The replacement keeps Quark's calculation/validation/update sequence and
    has its own local folding calculation, independent of direct folding.
    FoldBatchNormAfterConcat controls this pass; quantization exclusions do not
    freeze float graph optimization. Remaining BNs can be converted separately.

    The patch is idempotent: calling it multiple times has no effect.
    quark_patches restores the original method when its scope exits.

    Args:
        optimizer_cls: Quark Optimizer class to patch.
    """
    if getattr(optimizer_cls, '_fold_bn_after_concat_patched', False):
        return

    def _patched_fold_batch_norm_after_concat(self):
        """Rank-aware replacement for fold_batch_norm_after_concat."""
        if not getattr(self, "_fold_bn_after_concat", False):
            return

        def _get_folded_weight_bias(
            target_type, target_weight, target_bias, bn_gamma, bn_beta,
            bn_mean, bn_var, bn_epsilon, start, end, trans_b,
        ):
            multiplier = bn_gamma[start:end] / np.sqrt(bn_var[start:end] + bn_epsilon)
            bn_bias = bn_beta[start:end] - bn_mean[start:end] * multiplier
            if target_type == "Gemm":
                bn_weight = multiplier[:, None] if trans_b else multiplier[None, :]
            elif target_type == "ConvTranspose":
                bn_weight = multiplier.reshape([1, len(multiplier)] + [1] * (target_weight.ndim - 2))
            else:
                bn_weight = multiplier.reshape([len(multiplier)] + [1] * (target_weight.ndim - 1))
            folded_weight = target_weight.astype(np.float64) * bn_weight
            folded_bias = target_bias * multiplier + bn_bias
            return folded_weight.astype(target_weight.dtype), folded_bias.astype(target_weight.dtype)

        onnx_model = ONNXModel(self.model)
        onnx_model.topological_sort()
        graph = onnx_model.model.graph
        TARGET_OPS = ("ConvTranspose", "Gemm", "Conv")

        for node in list(graph.node):
            if node.op_type != "BatchNormalization" or node.domain not in ("", "ai.onnx"):
                continue
            if len(node.input) != 5 or len(node.output) != 1 or any(
                attr.name == "training_mode" and attr.i for attr in node.attribute
            ):
                logger.warning(f"BatchNorm '{node.name}' is not inference-only; skipping folding.")
                continue
            parent_node = onnx_model.get_parent(node, 0)
            if parent_node is None or parent_node.op_type != "Concat" or parent_node.domain not in ("", "ai.onnx"):
                continue
            # Preserve Concat input order, including repeated inputs, during channel slicing.
            producers = {name: producer for producer in graph.node for name in producer.output}
            grandparent_nodes = [producers.get(name) for name in parent_node.input]
            input_names = {info.name for info in graph.input}
            output_names = {info.name for info in graph.output}
            consumers = {}
            for consumer in graph.node:
                for name in consumer.input:
                    consumers[name] = consumers.get(name, 0) + 1
            if any(target is None or len(target.output) != 1
                   or consumers.get(target.output[0], 0) != 1 or target.output[0] in output_names
                   for target in [parent_node, *grandparent_nodes]):
                logger.warning(f"BatchNorm '{node.name}' has shared, exposed or missing producers; skipping folding.")
                continue

            target_parameters = []
            is_foldable = bool(grandparent_nodes)
            for target_node in grandparent_nodes:
                target_type = target_node.op_type
                if target_type not in TARGET_OPS or target_node.domain not in ("", "ai.onnx"):
                    is_foldable = False
                    break
                target_weight_init = onnx_model.get_initializer(target_node.input[1])
                if target_weight_init is None or target_weight_init.name in input_names:
                    is_foldable = False
                    break
                target_weight = onnx.numpy_helper.to_array(target_weight_init)
                if not np.issubdtype(target_weight.dtype, np.floating):
                    is_foldable = False
                    break
                trans_b = next((attr.i for attr in target_node.attribute if attr.name == "transB"), 0)
                if target_type == "ConvTranspose" and next(
                    (attr.i for attr in target_node.attribute if attr.name == "group"), 1
                ) != 1:
                    is_foldable = False
                    break
                channel_axis = (0 if trans_b else 1) if target_type == "Gemm" else (
                    1 if target_type == "ConvTranspose" else 0)
                channels = target_weight.shape[channel_axis]
                target_bias = np.zeros(channels, dtype=np.float64)
                if len(target_node.input) > 2 and target_node.input[2]:
                    target_bias_init = onnx_model.get_initializer(target_node.input[2])
                    if target_bias_init is None or target_bias_init.name in input_names:
                        is_foldable = False
                        break
                    values = onnx.numpy_helper.to_array(target_bias_init)
                    if target_type == "Gemm":
                        if values.ndim > 2 or (values.ndim == 2 and values.shape[0] != 1) or values.size not in (1, channels):
                            is_foldable = False
                            break
                        target_bias = np.broadcast_to(values, (1, channels)).reshape(-1).astype(np.float64)
                    elif values.shape == (channels,):
                        target_bias = values.astype(np.float64)
                    else:
                        is_foldable = False
                        break
                if target_type == "Gemm":
                    target_bias *= next((attr.f for attr in target_node.attribute if attr.name == "beta"), 1.0)
                target_parameters.append((target_weight, target_bias, channels, trans_b))
            if not is_foldable:
                logger.debug(f"BatchNorm '{node.name}' has unsupported or nonconstant Concat producers; skipping folding.")
                continue

            rank = 2 if grandparent_nodes[0].op_type == "Gemm" else target_parameters[0][0].ndim
            concat_axis = next((attr.i for attr in parent_node.attribute if attr.name == "axis"), None)
            if concat_axis is None or not -rank <= concat_axis < rank or concat_axis % rank != 1:
                logger.warning(f"BatchNorm '{node.name}' follows a non-channel Concat; skipping folding.")
                continue
            bn_initializers = [onnx_model.get_initializer(name) for name in node.input[1:]]
            if any(value is None for value in bn_initializers) or set(node.input[1:]) & input_names:
                logger.warning(f"BatchNorm '{node.name}' has nonconstant parameters; skipping folding.")
                continue
            bn_gamma, bn_beta, bn_mean, bn_var = [
                onnx.numpy_helper.to_array(value).astype(np.float64) for value in bn_initializers
            ]
            bn_epsilon = next((attr.f for attr in node.attribute if attr.name == "epsilon"), 1e-5)
            channels = sum(parameters[2] for parameters in target_parameters)
            if any(value.shape != (channels,) for value in (bn_gamma, bn_beta, bn_mean, bn_var)):
                logger.warning(f"BatchNorm '{node.name}' has incompatible channel dimensions; skipping folding.")
                continue
            if not all(np.isfinite(value).all() for value in (bn_gamma, bn_beta, bn_mean, bn_var)) or not np.all(bn_var + bn_epsilon > 0):
                logger.warning(f"BatchNorm '{node.name}' has invalid statistics; skipping folding.")
                continue

            names = {value.name for value in graph.initializer} | input_names | output_names
            names |= {name for operation in graph.node for name in (*operation.input, *operation.output)}
            start_idx = 0
            for target_node, (target_weight, target_bias, channels, trans_b) in zip(grandparent_nodes, target_parameters):
                end_idx = start_idx + channels
                folded_weight, folded_bias = _get_folded_weight_bias(
                    target_node.op_type, target_weight, target_bias, bn_gamma, bn_beta,
                    bn_mean, bn_var, bn_epsilon, start_idx, end_idx, trans_b,
                )
                # Copy shared/exposed constants rather than changing another operation's parameters.
                for index, values, base in (
                    (1, folded_weight, target_node.input[1] + "_bn_folded"),
                    (2, folded_bias, target_node.name + "_bias_bn_folded"),
                ):
                    old_name = target_node.input[index] if len(target_node.input) > index else ""
                    initializer = onnx_model.get_initializer(old_name) if old_name else None
                    uses = sum(name == old_name for operation in graph.node for name in operation.input)
                    if initializer is not None and uses == 1 and old_name not in output_names:
                        initializer.CopyFrom(onnx.numpy_helper.from_array(values, old_name))
                        continue
                    name, suffix = base, 0
                    while name in names:
                        suffix += 1
                        name = f"{base}_{suffix}"
                    names.add(name)
                    onnx_model.add_initializer(onnx.numpy_helper.from_array(values, name))
                    if len(target_node.input) > index:
                        target_node.input[index] = name
                    else:
                        target_node.input.append(name)
                if target_node.op_type == "Gemm":
                    for attr in target_node.attribute:
                        if attr.name == "beta":
                            attr.f = 1.0
                start_idx = end_idx
            parent_node.output[0] = node.output[0]
            onnx_model.remove_nodes([node])
            logger.info(f"Folded BatchNormalization '{node.name}' into {len(grandparent_nodes)} Concat producers.")

        onnx_model.clean_initializers()
        onnx_model.topological_sort()
        self.model = onnx_model.model

    optimizer_cls.fold_batch_norm_after_concat = _patched_fold_batch_norm_after_concat
    optimizer_cls._fold_bn_after_concat_patched = True


def _patch_fold_batch_norm(optimizer_cls):
    """
    Monkey-patch Quark's Optimizer.fold_batch_norm to correctly fold BatchNorm
    directly into Conv, ungrouped ConvTranspose and Gemm producers.

    Root causes in Quark's original implementation:
      - A fixed-rank ConvTranspose multiplier assumes 2D weights; broadcasting
        it against rank-3 ConvTranspose1D weights can introduce an extra
        dimension or fail because dimensions are incompatible.
      - Gemm uses a row-scaling calculation and rejects transB=0, although its
        output channels are columns of the stored weights in that orientation.
        Its bias beta coefficient must also be included in the folded bias.

    Fix: derive the multiplier shape from the producer layout and weight rank:
      - Conv1D [out, in, k]             -> [out, 1, 1]
      - Conv2D [out, in, kH, kW]        -> [out, 1, 1, 1]
      - ConvTranspose1D [in, out, k]    -> [1, out, 1]
      - ConvTranspose2D [in, out, kH, kW] -> [1, out, 1, 1]
      - Gemm transB=1 [out, in]        -> [out, 1]
      - Gemm transB=0 [in, out]        -> [1, out]
    Grouped ConvTranspose remains unsupported. Gemm folds beta * bias, then
    uses beta=1; alpha and transpose attributes remain unchanged.

    Additional corrections:
      - Use the ONNX epsilon default of 1e-5, not 1e-10.
      - Handle direct Conv explicitly instead of relying on prior ORT fusion.
      - Handle missing bias and scalar/vector/row-broadcast Gemm bias.
      - Require inference BN with compatible constant parameters, skip shared
        or exposed producer outputs and copy shared/exposed constants.

    The replacement keeps Quark's calculation/validation/update sequence and
    has its own local folding calculation, independent of the Concat patch.
    Direct folding is always attempted when this pass runs, independently of
    the Concat flag and quantization exclusions; graph-safety checks still apply.

    The patch is idempotent: calling it multiple times has no effect.
    quark_patches restores the original method when its scope exits.

    Args:
        optimizer_cls: Quark Optimizer class to patch.
    """
    if getattr(optimizer_cls, '_fold_bn_patched', False):
        return

    def _patched_fold_batch_norm(self):
        """Rank-aware replacement for fold_batch_norm."""
        def _get_folded_weight_bias(
            target_type, target_weight, target_bias, bn_gamma, bn_beta,
            bn_mean, bn_var, bn_epsilon, trans_b,
        ):
            multiplier = bn_gamma / np.sqrt(bn_var + bn_epsilon)
            bn_bias = bn_beta - bn_mean * multiplier
            if target_type == "Gemm":
                bn_weight = multiplier[:, None] if trans_b else multiplier[None, :]
            elif target_type == "ConvTranspose":
                bn_weight = multiplier.reshape([1, len(multiplier)] + [1] * (target_weight.ndim - 2))
            else:
                bn_weight = multiplier.reshape([len(multiplier)] + [1] * (target_weight.ndim - 1))
            folded_weight = target_weight.astype(np.float64) * bn_weight
            folded_bias = target_bias * multiplier + bn_bias
            return folded_weight.astype(target_weight.dtype), folded_bias.astype(target_weight.dtype)

        onnx_model = ONNXModel(self.model)
        onnx_model.topological_sort()
        graph = onnx_model.model.graph
        TARGET_OPS = ("ConvTranspose", "Gemm", "Conv")

        for node in list(graph.node):
            if node.op_type != "BatchNormalization" or node.domain not in ("", "ai.onnx"):
                continue
            if len(node.input) != 5 or len(node.output) != 1 or any(
                attr.name == "training_mode" and attr.i for attr in node.attribute
            ):
                logger.warning(f"BatchNorm '{node.name}' is not inference-only; skipping folding.")
                continue
            target_node = onnx_model.get_parent(node, 0)
            if target_node is None or target_node.op_type not in TARGET_OPS or target_node.domain not in ("", "ai.onnx"):
                continue
            input_names = {info.name for info in graph.input}
            output_names = {info.name for info in graph.output}
            uses = sum(name == target_node.output[0] for consumer in graph.node for name in consumer.input)
            if len(target_node.output) != 1 or uses != 1 or target_node.output[0] in output_names:
                logger.warning(f"BatchNorm '{node.name}' has a shared or exposed producer; skipping folding.")
                continue
            bn_initializers = [onnx_model.get_initializer(name) for name in node.input[1:]]
            if any(value is None for value in bn_initializers) or set(node.input[1:]) & input_names:
                logger.warning(f"BatchNorm '{node.name}' has nonconstant parameters; skipping folding.")
                continue
            bn_gamma, bn_beta, bn_mean, bn_var = [
                onnx.numpy_helper.to_array(value).astype(np.float64) for value in bn_initializers
            ]
            bn_epsilon = next((attr.f for attr in node.attribute if attr.name == "epsilon"), 1e-5)
            target_weight_init = onnx_model.get_initializer(target_node.input[1])
            if target_weight_init is None or target_weight_init.name in input_names:
                logger.debug(f"BatchNorm '{node.name}' has nonconstant producer weights; skipping folding.")
                continue
            target_weight = onnx.numpy_helper.to_array(target_weight_init)
            if not np.issubdtype(target_weight.dtype, np.floating):
                logger.debug(f"BatchNorm '{node.name}' has non-floating producer weights; skipping folding.")
                continue
            target_type = target_node.op_type
            trans_b = next((attr.i for attr in target_node.attribute if attr.name == "transB"), 0)
            if target_type == "ConvTranspose" and next(
                (attr.i for attr in target_node.attribute if attr.name == "group"), 1
            ) != 1:
                logger.debug(f"BatchNorm '{node.name}' follows grouped ConvTranspose; skipping folding.")
                continue
            channel_axis = (0 if trans_b else 1) if target_type == "Gemm" else (
                1 if target_type == "ConvTranspose" else 0)
            channels = target_weight.shape[channel_axis]
            if any(value.shape != (channels,) for value in (bn_gamma, bn_beta, bn_mean, bn_var)):
                logger.warning(f"BatchNorm '{node.name}' has incompatible channel dimensions; skipping folding.")
                continue
            if not all(np.isfinite(value).all() for value in (bn_gamma, bn_beta, bn_mean, bn_var)) or not np.all(bn_var + bn_epsilon > 0):
                logger.warning(f"BatchNorm '{node.name}' has invalid statistics; skipping folding.")
                continue
            target_bias = np.zeros(channels, dtype=np.float64)
            if len(target_node.input) > 2 and target_node.input[2]:
                target_bias_init = onnx_model.get_initializer(target_node.input[2])
                if target_bias_init is None or target_bias_init.name in input_names:
                    logger.debug(f"BatchNorm '{node.name}' has nonconstant producer bias; skipping folding.")
                    continue
                values = onnx.numpy_helper.to_array(target_bias_init)
                if target_type == "Gemm":
                    if values.ndim > 2 or (values.ndim == 2 and values.shape[0] != 1) or values.size not in (1, channels):
                        logger.debug(f"BatchNorm '{node.name}' has unsupported Gemm bias; skipping folding.")
                        continue
                    target_bias = np.broadcast_to(values, (1, channels)).reshape(-1).astype(np.float64)
                elif values.shape == (channels,):
                    target_bias = values.astype(np.float64)
                else:
                    logger.debug(f"BatchNorm '{node.name}' has incompatible producer bias; skipping folding.")
                    continue
            if target_type == "Gemm":
                target_bias *= next((attr.f for attr in target_node.attribute if attr.name == "beta"), 1.0)

            folded_weight, folded_bias = _get_folded_weight_bias(
                target_type, target_weight, target_bias, bn_gamma, bn_beta,
                bn_mean, bn_var, bn_epsilon, trans_b,
            )
            names = {value.name for value in graph.initializer} | input_names | output_names
            names |= {name for operation in graph.node for name in (*operation.input, *operation.output)}
            # Copy shared/exposed constants rather than changing another operation's parameters.
            for index, values, base in (
                (1, folded_weight, target_node.input[1] + "_bn_folded"),
                (2, folded_bias, target_node.name + "_bias_bn_folded"),
            ):
                old_name = target_node.input[index] if len(target_node.input) > index else ""
                initializer = onnx_model.get_initializer(old_name) if old_name else None
                uses = sum(name == old_name for operation in graph.node for name in operation.input)
                if initializer is not None and uses == 1 and old_name not in output_names:
                    initializer.CopyFrom(onnx.numpy_helper.from_array(values, old_name))
                    continue
                name, suffix = base, 0
                while name in names:
                    suffix += 1
                    name = f"{base}_{suffix}"
                names.add(name)
                onnx_model.add_initializer(onnx.numpy_helper.from_array(values, name))
                if len(target_node.input) > index:
                    target_node.input[index] = name
                else:
                    target_node.input.append(name)
            if target_type == "Gemm":
                for attr in target_node.attribute:
                    if attr.name == "beta":
                        attr.f = 1.0
            target_node.output[0] = node.output[0]
            onnx_model.remove_nodes([node])
            logger.info(f"Folded BatchNormalization '{node.name}' into '{target_node.name}'.")

        onnx_model.clean_initializers()
        onnx_model.topological_sort()
        self.model = onnx_model.model

    optimizer_cls.fold_batch_norm = _patched_fold_batch_norm
    optimizer_cls._fold_bn_patched = True


def _patch_convert_reduce_mean_to_global_avg_pool(optimizer_cls):
    """
    Extend quark's convert_reduce_mean_to_global_avg_pool to support 1D models.

    The original implementation (via check_reduce_mean_condition) only accepts
    ReduceMean with axes=[2, 3] (2D spatial reduce). For 1D time-series models,
    ReduceMean with axes=[2] is semantically equivalent to GlobalAveragePool and
    should receive the same hardware-friendly conversion.

    This patch handles:
      - axes=[2]    → GlobalAveragePool for 1D (NCL) input
      - axes=[2, 3] → GlobalAveragePool for 2D (NCHW) input (unchanged)

    keepdims handling:
      - keepdims=1 (or ONNX default): direct replacement — GAP output shape
        matches ReduceMean output shape (spatial dims retained as 1).
      - keepdims=0 (PyTorch default for x.mean(dim=2)): GAP is inserted with
        an intermediate output tensor, followed by a Squeeze node that removes
        the trailing 1-element dimension, restoring the original output shape.

    The patch is idempotent: calling it multiple times has no effect.
    """
    if getattr(optimizer_cls, '_reduce_mean_to_gap_patched', False):
        return

    def _check_reduce_mean_1d(model, node):
        """Return True if this ReduceMean reduces only over axis 2 (any keepdims value)."""
        # axes as attribute (opset ≤ 17 style, also used by PyTorch at opset 21)
        has_axes_attr = any(attr.name == "axes" for attr in node.attribute)
        if has_axes_attr:
            return any(
                attr.name == "axes" and list(attr.ints) == [2]
                for attr in node.attribute
            )
        # axes as second input tensor (opset 18+ style)
        if len(node.input) == 2:
            for init in model.graph.initializer:
                if init.name == node.input[1]:
                    axes = onnx.numpy_helper.to_array(init).tolist()
                    if axes == [2]:
                        return True
        return False

    def _get_keepdims(node):
        """Return the keepdims attribute value (ONNX default is 1)."""
        for attr in node.attribute:
            if attr.name == "keepdims":
                return int(attr.i)
        return 1  # ONNX default

    def _patched_convert_reduce_mean_to_global_avg_pool(self):
        """Convert ReduceMean (axes=[2] or axes=[2,3]) to GlobalAveragePool.

        For keepdims=0 nodes (PyTorch default for x.mean(dim)), a Squeeze node
        is inserted after GlobalAveragePool to match the original output rank.
        """
        nodes_to_remove = []
        onnx_model = ONNXModel(self.model)

        for node in onnx_model.model.graph.node:
            if node.op_type != "ReduceMean" or not self.should_quantize_node(node):
                continue

            is_2d = check_reduce_mean_condition(onnx_model.model, node)
            is_1d = _check_reduce_mean_1d(onnx_model.model, node)
            if not (is_2d or is_1d):
                continue

            dim_label = "axes=[2]" if is_1d else "axes=[2, 3]"
            keepdims = _get_keepdims(node)
            data_input = node.input[0]
            node_base_name = node.name or node.output[0]

            if keepdims == 1:
                # Direct replacement: GAP output shape == ReduceMean output shape.
                new_node = onnx.helper.make_node(
                    "GlobalAveragePool",
                    inputs=[data_input],
                    outputs=list(node.output),
                    name=node_base_name,
                )
                nodes_to_remove.append(node)
                onnx_model.model.graph.node.append(new_node)
            else:
                # keepdims=0: GAP outputs (N,C,1) or (N,C,1,1) but the original node outputs (N,C).
                # Insert GAP → Squeeze to restore the dropped dimension.
                gap_out = node.output[0] + "_gap_kd1"
                squeeze_axes_name = node.output[0] + "_squeeze_axes"

                gap_node = onnx.helper.make_node(
                    "GlobalAveragePool",
                    inputs=[data_input],
                    outputs=[gap_out],
                    name=node_base_name + "_gap",
                )
                # Squeeze axis 2 (the trailing 1-element dim produced by GAP).
                squeeze_axes = [2] if is_1d else [2, 3]
                squeeze_axes_init = onnx.numpy_helper.from_array(
                        np.array(squeeze_axes, dtype=np.int64), name=squeeze_axes_name
                    )
                squeeze_node = onnx.helper.make_node(
                    "Squeeze",
                    inputs=[gap_out, squeeze_axes_name],
                    outputs=list(node.output),
                    name=node_base_name + "_squeeze",
                )
                nodes_to_remove.append(node)
                onnx_model.model.graph.node.append(gap_node)
                onnx_model.model.graph.node.append(squeeze_node)
                onnx_model.model.graph.initializer.append(squeeze_axes_init)

            logger.info(
                f"Found ReduceMean {node.name} with {dim_label} (keepdims={keepdims}). "
                "Replacing with GlobalAveragePool."
            )

        onnx_model.remove_nodes(nodes_to_remove)
        onnx_model.clean_initializers()
        onnx_model.topological_sort()
        self.model = onnx_model.model

    optimizer_cls.convert_reduce_mean_to_global_avg_pool = _patched_convert_reduce_mean_to_global_avg_pool
    optimizer_cls._reduce_mean_to_gap_patched = True


def _patch_split_large_kernel_pool(optimizer_cls):
    """
    Extend quark's split_large_kernel_pool to support 1D GlobalAveragePool.

    The original implementation only handles 2D inputs (shape [N, C, H, W]).
    For 1D time-series inputs (shape [N, C, L]), it warns and skips.

    This patch adds 1D support: if the spatial length L > 512, the GAP is split
    into two consecutive 1D AveragePools (AveragePool(k1, stride=k1) followed
    by the original GlobalAveragePool now operating on L/k1 elements).
    This mirrors the 2D split strategy for AMD/Xilinx DPU kernel-size limits.

    The patch is idempotent: calling it multiple times has no effect.
    """
    if getattr(optimizer_cls, '_split_large_kernel_pool_patched', False):
        return

    def _get_factors(num):
        f = int(sqrt(num))
        while f > 1:
            if num % f == 0:
                return f, num // f
            f -= 1
        return 1, num

    def _patched_split_large_kernel_pool(self):
        """Split oversized GlobalAveragePool for both 2D (NCHW) and 1D (NCL) inputs."""
        onnx_model = ONNXModel(self.model)

        for node in onnx_model.model.graph.node:
            if node.op_type != "GlobalAveragePool" or not self.should_quantize_node(node):
                continue

            input_name = node.input[0]
            input_shape = None
            for info in onnx_model.model.graph.value_info:
                if info.name == input_name:
                    input_shape = [dim.dim_value for dim in info.type.tensor_type.shape.dim]
                    break

            if input_shape is None:
                logger.warning(f"Failed to get the input shape, skip optimizing for GlobalAveragePool {node.name}.")
                continue

            if len(input_shape) == 4:
                # 2D case (original logic)
                kh, kw = input_shape[2], input_shape[3]
                if not kh or not kw or kh * kw <= 512:
                    continue
                kh1, kh2 = _get_factors(kh)
                kw1, kw2 = _get_factors(kw)
                if kh1 * kw1 > 512 or kh2 * kw2 > 512:
                    logger.warning(
                        f"GlobalAveragePool {node.name}: after split kernel is still > 512. "
                        "Only one split is supported. Skipping."
                    )
                    continue
                split_tensor = node.input[0] + "_Split"
                pool_node = onnx.helper.make_node(
                    "AveragePool",
                    inputs=[node.input[0]],
                    outputs=[split_tensor],
                    kernel_shape=[kh1, kw1],
                    strides=[kh1, kw1],
                    name=split_tensor,
                )
                if not node.name:
                    node.name = node.output[0]
                node.input[0] = split_tensor
                onnx_model.model.graph.node.extend([pool_node])
                logger.info(
                    f"GlobalAveragePool {node.name}: split 2D kernel [{kh},{kw}] "
                    f"into AveragePool [{kh1},{kw1}] + GlobalAveragePool [{kh2},{kw2}]."
                )

            elif len(input_shape) == 3:
                # 1D case (new)
                kl = input_shape[2]
                if not kl or kl <= 512:
                    continue
                k1, k2 = _get_factors(kl)
                if k1 > 512 or k2 > 512:
                    logger.warning(
                        f"GlobalAveragePool {node.name}: after split 1D kernel [{k1},{k2}] "
                        "is still > 512. Only one split is supported. Skipping."
                    )
                    continue
                split_tensor = node.input[0] + "_Split"
                pool_node = onnx.helper.make_node(
                    "AveragePool",
                    inputs=[node.input[0]],
                    outputs=[split_tensor],
                    kernel_shape=[k1],
                    strides=[k1],
                    name=split_tensor,
                )
                if not node.name:
                    node.name = node.output[0]
                node.input[0] = split_tensor
                onnx_model.model.graph.node.extend([pool_node])
                logger.info(
                    f"GlobalAveragePool {node.name}: split 1D kernel [{kl}] "
                    f"into AveragePool [{k1}] + GlobalAveragePool [{k2}]."
                )

            else:
                logger.warning(
                    f"GlobalAveragePool {node.name}: unsupported input rank "
                    f"{len(input_shape)}, skipping."
                )

        onnx_model.clean_initializers()
        onnx_model.topological_sort()
        self.model = onnx_model.model

    optimizer_cls.split_large_kernel_pool = _patched_split_large_kernel_pool
    optimizer_cls._split_large_kernel_pool_patched = True


def _patch_convert_bn_to_conv(optimizer_cls):
    """
    Extend quark's convert_bn_to_conv to support 1D (NCL) BatchNormalization nodes.

    The original implementation only handles 4D inputs ([N, C, H, W]) by converting
    a standalone BN to a depthwise Conv2d(1×1). For 1D time-series models the BN
    input has shape [N, C, L] (rank 3), causing quark to emit:

        QUARK-WARNING: Fail to convert bn <name> to conv because BatchNormalization's
                       input or shape does not meet the requirements

    This patch adds a 1D branch: when the BN input is rank-3, the node is converted
    to a depthwise Conv1d with kernel_shape=[1], which is the 1D equivalent and is
    fully hardware-compatible.

    It also handles a rank-2 input [N, C] (BN in a classifier head after GlobalAveragePool +
    Squeeze/Reshape, before Gemm/MatMul): Unsqueeze -> depthwise Conv1d(kernel=1) -> Squeeze.
    Left alone, that BN stays a float op with per-tensor int8 parameters, which breaks the N6.

    Explicitly excluded BNs are not converted. Missing shape information is
    reported, leaving the node unchanged.

    The patch is idempotent: calling it multiple times has no effect.
    """
    if getattr(optimizer_cls, '_convert_bn_to_conv_patched', False):
        return

    def _get_folded_conv_weights(bn_gamma, bn_beta, bn_mm, bn_mv, bn_epsilon):
        if bn_gamma is not None:
            multiplier = bn_gamma / np.sqrt(bn_mv + bn_epsilon)
        else:
            multiplier = 1.0 / np.sqrt(bn_mv + bn_epsilon)
        weights = multiplier  # shape (C,) — will be reshaped per rank
        bias = bn_beta + (-bn_mm) * multiplier if bn_beta is not None else (-bn_mm) * multiplier
        return weights, bias

    def _patched_convert_bn_to_conv(self):
        """Convert standalone BN to depthwise Conv (1×1 for 2D, kernel=[1] for 1D)."""
        if "BatchNormalization" not in self.op_types_to_quantize:
            self.op_types_to_quantize.append("BatchNormalization")
        nodes_to_remove = []
        onnx_model = ONNXModel(self.model)
        init_name = onnx_model.get_initializer_name_set()

        for node in onnx_model.model.graph.node:
            if node.op_type != "BatchNormalization" or node.domain not in ("", "ai.onnx") or not self.should_quantize_node(node):
                continue
            if len(node.input) != 5 or len(node.output) != 1 or any(
                attr.name == "training_mode" and attr.i for attr in node.attribute
            ):
                logger.warning(f"Skip converting BatchNorm '{node.name}': not an inference-only node.")
                continue

            input_name = node.input[0]
            input_shape = None
            for info in (*onnx_model.model.graph.input, *onnx_model.model.graph.value_info,
                         *onnx_model.model.graph.output):
                if info.name == input_name:
                    input_shape = [dim.dim_value for dim in info.type.tensor_type.shape.dim]
                    break

            if input_shape is None:
                logger.warning(f"Skip converting BatchNorm '{node.name}': input shape is unavailable.")
                continue

            if len(input_shape) not in (2, 3, 4):
                logger.warning(
                    f"Fail to convert bn {node.name} to conv because BatchNormalization's "
                    f"input rank {len(input_shape)} is not supported (expected 2, 3 or 4)."
                )
                continue

            missing = ", ".join(n for n in node.input[1:] if n not in init_name)
            if missing:
                logger.warning(
                    f"Skip converting bn to conv for node '{node.name}': "
                    f"missing initializer(s): {missing}."
                )
                continue

            bn_epsilon = next((a.f for a in node.attribute if a.name == "epsilon"), 1e-5)
            bn_gamma = onnx.numpy_helper.to_array(onnx_model.get_initializer(node.input[1]))
            bn_beta  = onnx.numpy_helper.to_array(onnx_model.get_initializer(node.input[2]))
            bn_mm    = onnx.numpy_helper.to_array(onnx_model.get_initializer(node.input[3]))
            bn_mv    = onnx.numpy_helper.to_array(onnx_model.get_initializer(node.input[4]))

            try:
                w, b = _get_folded_conv_weights(bn_gamma, bn_beta, bn_mm, bn_mv, bn_epsilon)
                num_ch = bn_mm.shape[0]

                if len(input_shape) == 4:
                    # 2D: depthwise Conv2d(1×1) — matches original quark logic.
                    w_tensor = onnx.numpy_helper.from_array(
                        w.reshape(num_ch, 1, 1, 1).astype(np.float32),
                        name=node.output[0] + "_bn2conv_w",
                    )
                    new_node = onnx.helper.make_node(
                        "Conv",
                        inputs=[node.input[0],
                                node.output[0] + "_bn2conv_w",
                                node.output[0] + "_bn2conv_b"],
                        outputs=[node.output[0]],
                        group=num_ch,
                        kernel_shape=[1, 1],
                        strides=[1, 1],
                        name=node.name,
                    )
                else:
                    # 1D: depthwise Conv1d(kernel=1). A rank-2 [N, C] input is wrapped in Unsqueeze/Squeeze.
                    w_tensor = onnx.numpy_helper.from_array(
                        w.reshape(num_ch, 1, 1).astype(np.float32),
                        name=node.output[0] + "_bn2conv_w",
                    )
                    rank2 = len(input_shape) == 2
                    conv_in = node.input[0]
                    conv_out = node.output[0]
                    if rank2:
                        axes_name = node.output[0] + "_bn2conv_axes"
                        conv_in = node.output[0] + "_bn2conv_in3d"
                        conv_out = node.output[0] + "_bn2conv_out3d"
                        onnx_model.model.graph.initializer.append(
                            onnx.numpy_helper.from_array(np.array([2], dtype=np.int64), name=axes_name))
                        onnx_model.model.graph.node.append(onnx.helper.make_node(
                            "Unsqueeze", [node.input[0], axes_name], [conv_in], name=node.name + "_unsqueeze"))
                        onnx_model.model.graph.node.append(onnx.helper.make_node(
                            "Squeeze", [conv_out, axes_name], [node.output[0]], name=node.name + "_squeeze"))
                    new_node = onnx.helper.make_node(
                        "Conv",
                        inputs=[conv_in,
                                node.output[0] + "_bn2conv_w",
                                node.output[0] + "_bn2conv_b"],
                        outputs=[conv_out],
                        group=num_ch,
                        kernel_shape=[1],
                        strides=[1],
                        name=node.name,
                    )

                b_tensor = onnx.numpy_helper.from_array(
                    b.astype(np.float32),
                    name=node.output[0] + "_bn2conv_b",
                )
                onnx_model.model.graph.initializer.extend([w_tensor, b_tensor])
                onnx_model.model.graph.node.append(new_node)
                nodes_to_remove.append(node)
                dim_label = {4: "2D Conv(1×1)", 3: "1D Conv(kernel=1)", 2: "Unsqueeze + 1D Conv(kernel=1) + Squeeze"}[len(input_shape)]
                logger.info(
                    f"Found BatchNormalization node {node.name}. "
                    f"Replacing with depthwise {dim_label}."
                )
            except Exception as exc:
                logger.warning(
                    f"Fail to generate conv weights/bias for {node.name}: {exc}. "
                    "Skipping BN-to-Conv conversion."
                )

        onnx_model.remove_nodes(nodes_to_remove)
        onnx_model.clean_initializers()
        onnx_model.topological_sort()
        self.model = onnx_model.model

    optimizer_cls.convert_bn_to_conv = _patched_convert_bn_to_conv
    optimizer_cls._convert_bn_to_conv_patched = True



_INT32_MAX = float(2 ** 31 - 1)
_BIAS_HEADROOM_FROZEN = 1.0001  # same margin as ORT's _adjust_weight_scale_for_int32_bias: the bias does not move
_BIAS_HEADROOM_TRAINED = 1.1  # margin for the drift of the bias when AdaQuant optimizes it (UpdateBias)
_DQ_OUTPUT_SUFFIX = "_DequantizeLinear_Output"


def _bias_headroom(quantizer):
    """Margin on the int32 bias bound: large only if AdaQuant will move the bias (FastFinetune.UpdateBias)."""
    fast_finetune = (getattr(quantizer, "extra_options", None) or {}).get("FastFinetune") or {}
    return _BIAS_HEADROOM_TRAINED if fast_finetune.get("UpdateBias", False) else _BIAS_HEADROOM_FROZEN


def _scalar(scale):
    if scale is None:
        return None
    scale = np.asarray(scale, dtype=np.float64).reshape(-1)
    return float(scale[0]) if scale.size == 1 else None


def _patch_limit_weight_scale_for_int32_bias(quantizer_cls):
    """
    Select weight scales to control int32 bias representability before AdaQuant.
    With CalibrateBiasClipping, affected channels select the scale that minimizes robust local reconstruction
    error, balancing bias clipping against weight rounding. The activation scale remains calibrated and the bias
    scale follows s_a * s_w * beta. Without calibration, the analytical int32 representability bound is used.

    Quark selects weight scales without ORT's bias adjustment. The analytical endpoint represents the bias in
    int32 with a margin for AdaQuant updates; calibration may prefer a smaller scale and accept bias clipping to
    preserve weight resolution. Changed weights are re-quantized from their float values, scales remain powers
    of two when required, and AdaQuant learns on the selected grid.

    Active only when `quantizer_cls._limit_weight_scale` is True. The patch is idempotent.
    """
    if getattr(quantizer_cls, '_limit_weight_scale_patched', False):
        return

    original = quantizer_cls.quantize_weight_per_channel_impl
    original_per_tensor = quantizer_cls.quantize_initializer_impl
    original_init = quantizer_cls.__init__

    def _init_with_scale_snapshot(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._scale_weight_nodes = {}
        for node in self.model.nodes():
            if node.op_type in ("Conv", "MatMul", "Gemm") and len(node.input) > 1:
                self._scale_weight_nodes.setdefault(node.input[1], []).append(node)
        needs_snapshot = (
            getattr(quantizer_cls, "_calibrate_bias_clipping", False)
            and getattr(quantizer_cls, "_scale_calibration", None) is not None
        )
        if needs_snapshot:
            # Deferred node removals can make the graph temporarily invalid during weight quantization.
            self._scale_probe_model = onnx.ModelProto()
            self._scale_probe_model.CopyFrom(self.model.model)

    def _input_parameters(self, input_name, node_name):
        params = getattr(self, "quantization_params", None) or {}
        if input_name in params:
            info = params[input_name].get_for_consumer(node_name)
            scale, zero_point = _scalar(info["scale"]), np.asarray(info["zero_point"])
            if zero_point.size == 1 and zero_point.dtype in (np.int8, np.uint8, np.int16, np.uint16):
                limits = np.iinfo(zero_point.dtype)
                zp = float(zero_point.reshape(-1)[0])
                return scale, (limits.min - zp, limits.max - zp)
            return scale, None
        return _scalar(self._get_tensor_quantization_scale(input_name, node_name)), None

    def _adjust(self, weight_name, result, channel_axis, reduce_range, keep_float_weight, per_tensor=False):
        bias_enabled = getattr(quantizer_cls, '_limit_weight_scale', False)
        if not bias_enabled:
            return result

        nodes = self._scale_weight_nodes.get(weight_name, ())
        if len(nodes) != 1:
            if nodes:
                logger.warning(f"Scale correction skipped for shared weight '{weight_name}'.")
            return result
        node = nodes[0]
        bias_name, info = next(
            ((b, i) for b, i in self.bias_to_quantize.items() if i.weight_name == weight_name), (None, None)
        )

        q_name, zp_name, scale_name = result
        inits = self.model.initializer()
        weight_init = find_by_name(weight_name, inits)
        bias_init = find_by_name(bias_name, inits) if bias_name else None
        scale_init, zp_init = find_by_name(scale_name, inits), find_by_name(zp_name, inits)
        if None in (weight_init, scale_init, zp_init):
            return result
        weight_qType = zp_init.data_type
        if weight_qType not in (onnx.TensorProto.INT8, onnx.TensorProto.INT16):
            return result

        input_name = info.input_name if info is not None else node.input[0]
        if input_name.endswith(_DQ_OUTPUT_SUFFIX):  # nodes already rewritten by the quantizer consume DQ outputs
            input_name = input_name[:-len(_DQ_OUTPUT_SUFFIX)]
        s_a, activation_range = _input_parameters(self, input_name, node.name)
        s_w = onnx.numpy_helper.to_array(scale_init).astype(np.float64).reshape(-1)
        weights = onnx.numpy_helper.to_array(weight_init)
        if channel_axis is None:
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            channel_axis = 0 if node.op_type == "Conv" or (node.op_type == "Gemm" and attrs.get("transB", 0)) else -1
        axis = channel_axis % weights.ndim
        if per_tensor:
            s_w = np.repeat(s_w, weights.shape[axis])
        if s_a is None or weights.shape[axis] != s_w.size or onnx.numpy_helper.to_array(zp_init).any():
            return result
        from quark.onnx.quantization.quant_utils import get_qmin_qmax_for_qType

        overrides = (self.tensor_quant_overrides.get_per_tensor_overrides(weight_name, default_val={}) if per_tensor
                     else self.tensor_quant_overrides.get_per_channel_overrides(weight_name, default_val=[{"axis": axis}])[0])
        reduced = overrides.get("reduce_range", self.reduce_range if per_tensor else self.reduce_range and reduce_range)
        qmin, qmax = get_qmin_qmax_for_qType(
            weight_qType, reduced, overrides.get("symmetric", self.is_weight_symmetric))
        qmin, qmax = float(qmin), float(qmax)

        s_bias = np.zeros_like(s_w)
        if bias_enabled and bias_init is not None and info is not None:
            bias = onnx.numpy_helper.to_array(bias_init).astype(np.float64).reshape(-1)
            if bias.size == s_w.size:
                s_bias = np.abs(bias) * _bias_headroom(self) / (s_a * info.beta * _INT32_MAX)
        beta = info.beta if info is not None else 1.0
        with np.errstate(divide="ignore"):
            keep_pow2 = getattr(self, "use_power_of_2_scale", False) and np.allclose(np.log2(s_w), np.round(np.log2(s_w)))
            new_s = 2.0 ** np.ceil(np.log2(s_bias)) if keep_pow2 else s_bias
        # The bias bound is applied first: it changes the weight scale, which the next step has to start from.
        s_base = np.where(s_w < s_bias, new_s, s_w)
        if per_tensor:
            s_base[:] = s_base.max()
        if (getattr(quantizer_cls, "_calibrate_bias_clipping", False)
                and getattr(quantizer_cls, "_scale_calibration", None) is not None and (s_base > s_w).any()):
            from .scale_selection import calibration_probe, choose_widening_factors, is_supported

            if weight_qType not in (onnx.TensorProto.INT8, onnx.TensorProto.INT16) or not is_supported(node):
                logger.warning(f"Calibration bias scale selection unsupported for '{weight_name}'; using analytical bound.")
            else:
                probe = calibration_probe(self)
                in_name = probe.resolve(node.input[0])
                if in_name is None:
                    raise ValueError(f"Cannot resolve calibration input for bias scale selection of '{weight_name}'.")
                factors = choose_widening_factors(
                    node, (values[0] for values in probe.batches([in_name])),
                    weights, axis, s_w, s_a, bias, beta,
                    qmax,
                    s_base / s_w, float("inf"), power_of_two=keep_pow2, n_samples=len(probe.samples),
                    activation_range=activation_range, per_tensor=per_tensor, qmin=qmin,
                )
                s_base = s_w * factors
                logger.info(
                    f"Calibration bias scales, '{weight_name}': {int((factors > 1).sum())}/{s_w.size} channels "
                    f"widened by up to {np.log2(factors.max()):.2f} bits."
                )
        s_new = s_base.astype(onnx.helper.tensor_dtype_to_np_dtype(scale_init.data_type)).astype(np.float64)
        too_small = s_new > s_w
        if not too_small.any():
            return result
        bias_widened = s_base > s_w

        stored = (s_new[:1] if per_tensor else s_new).astype(onnx.helper.tensor_dtype_to_np_dtype(scale_init.data_type))
        scale_init.CopyFrom(onnx.numpy_helper.from_array(stored.reshape(tuple(scale_init.dims)), scale_name))

        if not keep_float_weight:
            q_init = find_by_name(q_name, self.model.initializer())
            q_old = onnx.numpy_helper.to_array(q_init)
            shape = [1] * weights.ndim
            shape[axis] = -1
            q_new = np.clip(np.rint(weights.astype(np.float64) / s_new.reshape(shape)), qmin, qmax)
            q_new = np.where(too_small.reshape(shape), q_new, q_old).astype(q_old.dtype)
            q_init.CopyFrom(onnx.numpy_helper.from_array(q_new, q_name))

        if bias_widened.any():
            shift = np.log2(s_base[bias_widened] / s_w[bias_widened]).max()
            logger.info(
                f"Widened the scale of {int(bias_widened.sum())}/{s_w.size} channels of weight '{weight_name}' "
                f"(up to x{2 ** shift:.3g}) for int32 bias quantization."
            )
        return result

    def _limited(self, weight_name, weight_qType, channel_axis, reduce_range=True, keep_float_weight=False):
        result = original(self, weight_name, weight_qType, channel_axis, reduce_range, keep_float_weight)
        return _adjust(self, weight_name, result, channel_axis, reduce_range, keep_float_weight)

    def _limited_per_tensor(self, weight, qType, reduce_range=False, keep_float_weight=False):
        result = original_per_tensor(self, weight, qType, reduce_range, keep_float_weight)
        return _adjust(self, weight.name, result, None, reduce_range, keep_float_weight, per_tensor=True)

    quantizer_cls.__init__ = _init_with_scale_snapshot
    quantizer_cls.quantize_weight_per_channel_impl = _limited
    quantizer_cls.quantize_initializer_impl = _limited_per_tensor
    quantizer_cls._limit_weight_scale_patched = True


def _patch_align_slice(quantizer_cls):
    """
    Make the `AlignSlice` extra option effective for `BaseExtendedQDQQuantizer` (int8 activations).

    A Slice only selects values, so its input and output must share one scale and zero point. Quark applies
    `AlignSlice` in the refinement step of `ExtendedQDQQuantizer` and `XINT8QDQQuantizer` only: the base
    quantizer, used for int8 activations without Qmn, never runs it, so the option is silently ignored there.

    This patch aligns the Slice on the base quantizer's graph. The direction differs from Quark's (input to
    output): with asymmetric int8 the quantizer folds the ReLU that follows a Slice into the range of the Slice
    output (zero point -128), so copying the input parameters to the output would drop that ReLU. The output
    parameters are copied to the input instead, which keeps the ReLU (it commutes with the Slice) and is the
    usual Conv-ReLU fusion. Shared or exposed input tensors are left unchanged with a warning.
    `ExtendedQDQQuantizer` overrides `quantize_model` and keeps its own refinement, so it is not aligned twice.

    Active only if `AlignSlice` is set in the extra options. The patch is idempotent.
    """
    if getattr(quantizer_cls, '_align_slice_patched', False):
        return

    original = quantizer_cls.quantize_model

    def _quantize_model(self):
        model = original(self)
        if not (getattr(self, "extra_options", None) or {}).get("AlignSlice", False):
            return model
        from quark.onnx.postprocess.refinement.refine import QuantInfoManager
        manager = QuantInfoManager(self.model)
        graph = manager.model.model.graph
        consumers = {}
        for node in graph.node:
            for name in set(node.input):
                consumers[name] = consumers.get(name, 0) + 1
        exposed = {output.name for output in graph.output}
        warned = set()
        # Consecutive Slices propagate the parameters one step per pass: a chain of k Slices needs at most k passes.
        slices = [node for node in graph.node if node.op_type == "Slice"]
        for _ in slices:
            manager.has_change = False
            for node in slices:
                info = manager.parser.find_target_node_qdqs(node)
                if not info["input_qdqs"] or not info["output_qdqs"]:
                    continue
                output_q, output_dq = info["output_qdqs"][0]
                if output_q is None or output_dq is None:
                    continue
                quant_info = manager.get_quant_info(output_q)
                for input_dq, input_q in info["input_qdqs"]:
                    if input_dq is None or input_q is None:
                        continue
                    if manager.quant_info_equal(quant_info, manager.get_quant_info(input_dq)):
                        continue
                    affected = (input_q.input[0], input_q.output[0], input_dq.output[0])
                    if any(consumers.get(name, 0) > 1 or name in exposed for name in affected):
                        if node.name not in warned:
                            logger.warning(
                                f"Slice alignment skipped for '{node.name}': its input is shared or exposed."
                            )
                            warned.add(node.name)
                        continue
                    manager.set_quant_info(input_dq, quant_info)
                    if input_q.input[1:] != input_dq.input[1:]:
                        manager.set_quant_info(input_q, quant_info)
                    manager.has_change = True
            if not manager.has_change:
                break
        return manager.model.model

    quantizer_cls.quantize_model = _quantize_model
    quantizer_cls._align_slice_patched = True


def _patch_onnxslim_slice_shape_data():
    """
    Fix onnxslim's symbolic shape inference, which corrupts "same" padding computed with Slice + Transpose.

    The Slice shape handler propagates "shape data" (known constant values) by slicing the flat Python list
    along axis 0, which is only valid when the input is a 1-D tensor. PyTorch exports the dynamic "same"
    padding of Conv1d as Reshape([-1, 2]) -> Slice(step -1) -> Transpose -> Reshape([-1]) on the pads
    [left, right, 0, ...]. The slice must reverse the ROWS of the 2-D tensor, but onnxslim reverses the flat
    list instead, so left and right are swapped ([16, 15] instead of [15, 16] for a kernel of 32) and the
    quantized model no longer preserves the padding. With this patch the shape data is only propagated through a
    Slice of a 1-D tensor, other cases are left to onnxruntime constant folding, which is correct.

    Quark runs onnxslim in-process (`SimplifyModel`, on by default), so this must be applied before
    quantizing. The patch is idempotent and does nothing if onnxslim is not installed.
    """
    try:
        from onnxslim.core.shape_inference.standard_ops.tensor.slice import SliceHandler
    except ImportError:
        return
    if getattr(SliceHandler, '_sympy_data_rank_patched', False):
        return

    original = SliceHandler.infer_shape

    def _infer_shape(self, node, ctx):
        out = node.output[0]
        had_data, previous = out in ctx.sympy_data_, ctx.sympy_data_.get(out)
        original(self, node, ctx)
        if len(ctx.get_shape(node, 0)) != 1:
            if had_data:
                ctx.sympy_data_[out] = previous
            else:
                ctx.sympy_data_.pop(out, None)

    SliceHandler.infer_shape = _infer_shape
    SliceHandler._sympy_data_rank_patched = True
