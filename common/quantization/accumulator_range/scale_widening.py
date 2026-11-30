# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""
Accuracy-first accumulator correction, using analytical signs and calibrated weight-scale selection.

`optimize_accumulator_range` loads and indexes a QDQ model once, applies only analytically safe sign alignments,
then searches scales for any remaining measured MAC excess. Alignment can raise the weight-dependent clamp but
does not necessarily remove the 32-bit ceiling, so aligned layers are still checked. Bias is excluded from MAC
peaks and added after saturation. The actual row-sum clamp is recomputed for each scale combination, capped at
2^30 for headroom; assuming the ceiling alone is insufficient when sign alignment is not possible.

Widening can lower the clamp too. The grid therefore extends to the minimum clamp (or zero weights, whichever
comes first), not just the current peak/clamp ratio. Factor 1 is always included. The shared search minimizes
trimmed normalized local output error over this finite grid, allowing rare saturation when widening costs more.
It is not a guarantee of zero saturation, optimal end-to-end accuracy, or exact target running-sum behavior.

Post-quantization calibration uses one immutable snapshot after sign alignment: one pass for MAC peaks and one
shared pass for all affected layer inputs, rather than re-running the network for every layer. Parameters shared
with another branch or exposed as graph outputs are copied before rewriting; only one final model is saved.

Widening acts on the activation scale too (`activation_widening.py`): with 16-bit activations the clamp follows the
integer weight sums, so a weight widening lowers it as much as the accumulation, while an activation widening
leaves it unchanged. Activation and weight factors are searched jointly per group of quantizers sharing a scale.

The same correction runs twice on the QDQ model: in memory between Quark's quantization and its post-quantization
algorithms (AdaQuant then learns on the corrected grid), and on the saved model, for the residual risks left by
the weights AdaQuant changed. Without representative data widening is skipped; analytical sign alignment remains.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.capi import onnxruntime_pybind11_state as ort_errors
from quark.common.utils.log import ScreenLogger

from .activation_widening import RoundingNoise, activation_groups, apply_gain, candidate_gains
from .rule import CEILING_BITS, MIN_CLAMP_BITS, row_clamp_bits
from .sign_alignment import _align_quantized_model, _attrs, _graph_view, _is, _quantizer_params, _zero
from ..scale_selection import INT32_MAX, INT32_MIN, CalibrationProbe, WideningSearch, is_power_of_two, is_supported

logger = ScreenLogger(__name__)

_WEIGHT_QMAX = {onnx.TensorProto.INT8: 127.0, onnx.TensorProto.INT16: 32767.0}


class AccumulatorRangeResult(NamedTuple):
    aligned_layers: int
    widened_layers: int
    widened_activations: int = 0


def accumulator_calibration_samples(data):
    """
    Real calibration `(samples, input_name)` for the accumulator range, or `(None, None)` with a warning when
    the data is synthetic, absent or empty. The accumulation must be measured on the real activations, so
    random calibration data (`DataReader.is_fake_data`) is rejected, like the int32 bias calibration.
    """
    samples = getattr(data, "data_list", None)
    input_name = getattr(data, "input_name", None)
    if samples is not None and len(samples) and input_name and not getattr(data, "is_fake_data", False):
        return samples, input_name
    logger.warning(
        "AccumulatorRange requested without representative calibration data "
        "(missing, empty, synthetic, or without an input name); skipping the accumulation measurement."
    )
    return None, None


def measure_channel_peaks(model: onnx.ModelProto, samples, input_name: str) -> dict:
    """Max |out| of each channel of every Conv / MatMul / Gemm of `model` over `samples`; {} if it cannot be run."""
    try:
        return CalibrationProbe(model, samples, input_name).peaks()
    except (ort_errors.Fail, ort_errors.InvalidArgument, ort_errors.InvalidGraph,
            ort_errors.NotImplemented, ort_errors.RuntimeException) as err:
        logger.warning(f"Accumulator range: could not measure the accumulations ({err}).")
        return {}


def widening_needed(peak, s_a, s_w, bits: float = CEILING_BITS):
    """Factor (>= 1) by which each channel's scale must grow for its accumulation peak to be under 2^bits."""
    return np.maximum(peak / (s_a * s_w) / 2.0 ** bits, 1.0)


def _search_bounds(peak, weights, axis, s_a, s_w, qmax, act_bits, bits=CEILING_BITS, qmin=None):
    rows = np.moveaxis(weights, axis, 0).reshape(len(s_w), -1)
    integer = np.clip(np.rint(rows / s_w[:, None]), -qmax if qmin is None else qmin, qmax)
    current_bits = min(float(row_clamp_bits(np.abs(integer.sum(axis=1)), act_bits).max()), bits)
    if (widening_needed(peak, s_a, s_w, current_bits) <= 1).all():
        return None
    # Past the all-zero weight grid there is no MAC left to improve by further widening.
    zero_weights = np.maximum(2 * np.max(np.abs(rows), axis=1) / s_w, 1.0)
    return np.minimum(widening_needed(peak, s_a, s_w, min(MIN_CLAMP_BITS, bits)), zero_weights)


def _layer_parameters(g, node):
    dq_w, dq_x = g.producers.get(node.input[1]), g.producers.get(node.input[0])
    if (dq_w is None or dq_x is None or not _is(dq_w, "DequantizeLinear")
            or not _is(dq_x, "DequantizeLinear") or len(dq_w.input) < 2
            or any(name not in g.inits for name in dq_w.input[:2])
            or _attrs(dq_w).get("block_size", 0) or not _zero(g, dq_w.input[2] if len(dq_w.input) > 2 else "")):
        return None
    w_init = g.inits[dq_w.input[0]]
    if w_init.data_type not in _WEIGHT_QMAX:
        return None
    weights = numpy_helper.to_array(w_init)
    axis = 0 if node.op_type == "Conv" or (node.op_type == "Gemm" and _attrs(node).get("transB", 0)) else 1
    if (node.op_type == "Conv" and weights.ndim not in (3, 4, 5)) or (node.op_type != "Conv" and weights.ndim != 2):
        return None
    channels = weights.shape[axis]
    scale_w = numpy_helper.to_array(g.inits[dq_w.input[1]])
    if (scale_w.size not in (1, channels) or scale_w.dtype != np.float32
            or (scale_w.size > 1 and _attrs(dq_w).get("axis", 1) % weights.ndim != axis)):
        return None
    s_w = np.broadcast_to(scale_w.astype(np.float64).reshape(-1), (channels,))
    previous = g.producers.get(dq_x.input[0])
    known = _quantizer_params(g, previous) if previous is not None and _is(previous, "QuantizeLinear") else None
    x_params = _quantizer_params(g, dq_x, known[4] if known else None)
    if x_params is None or x_params[0].size != 1 or x_params[1].size != 1:
        return None
    s_a, zp = float(x_params[0][0]), float(x_params[1][0])
    act_bits = 8 if x_params[3] - x_params[2] == 255 else 16
    dq_b, bias, bias_scale, bias_axis = None, None, None, 0
    if len(node.input) > 2 and node.input[2]:
        dq_b = g.producers.get(node.input[2])
        if (dq_b is None or not _is(dq_b, "DequantizeLinear") or len(dq_b.input) < 2
                or any(name not in g.inits for name in dq_b.input[:2])
                or _attrs(dq_b).get("block_size", 0) or not _zero(g, dq_b.input[2] if len(dq_b.input) > 2 else "")
                or g.inits[dq_b.input[0]].data_type != onnx.TensorProto.INT32):
            return None
        b_int = numpy_helper.to_array(g.inits[dq_b.input[0]])
        if b_int.shape not in ((channels,), (1, channels)):
            return None
        bias_axis = b_int.ndim - 1
        bias_scale = numpy_helper.to_array(g.inits[dq_b.input[1]]).astype(np.float64).reshape(-1)
        if (bias_scale.size not in (1, channels)
                or (bias_scale.size > 1 and _attrs(dq_b).get("axis", 1) % b_int.ndim != bias_axis)):
            return None
        if not np.isfinite(bias_scale).all() or (bias_scale <= 0).any():
            raise ValueError(f"Invalid bias scales for accumulator correction of '{node.name}'.")
        bias = b_int.reshape(-1).astype(np.float64) * bias_scale
    if not np.isfinite(s_w).all() or (s_w <= 0).any():
        raise ValueError(f"Invalid weight scales for accumulator correction of '{node.name}'.")
    shape = [1] * weights.ndim
    shape[axis] = -1
    return SimpleNamespace(
        node=node, dq_w=dq_w, dq_b=dq_b, weights=weights, axis=axis, shape=shape, s_w=s_w, s_a=s_a,
        scale_w=scale_w, bias=bias, bias_scale=bias_scale, bias_axis=bias_axis,
        act_bits=act_bits, activation_range=(x_params[2] - zp, x_params[3] - zp),
        qmax=_WEIGHT_QMAX[w_init.data_type], qmin=float(np.iinfo(weights.dtype).min),
    )


def _shared_input_batches(probe, names, searches):
    """Regroup all requested tensors together; every calibration input runs through the graph only once."""
    buffers, filled = [[] for _ in names], 0
    for values in probe.batches(names):
        start = 0
        while start < values[0].shape[0]:
            size = min(search.chunk_size for search in searches)
            input_size = sum(max(v[0].size, 1) for v in values)
            size = min(size, max(1, (1 << 23) // input_size))
            take = min(size - filled, values[0].shape[0] - start)
            for buffer, value in zip(buffers, values):
                buffer.append(value[start:start + take])
            start, filled = start + take, filled + take
            if filled >= size:
                yield dict(zip(names, (np.concatenate(b) for b in buffers)))
                buffers, filled = [[] for _ in names], 0
    if filled:
        yield dict(zip(names, (np.concatenate(b) for b in buffers)))


def _fresh_name(g, name):
    base, index = name + "_accumulator", 0
    name = base
    while name in g.inits or name in g.producers or name in g.uses or name in g.outputs or name in g.inputs:
        index += 1
        name = f"{base}_{index}"
    return name


def _own_dq(g, node, index, pending):
    dq = g.producers[node.input[index]]
    shared = g.uses.get(dq.output[0], 0) != 1 or dq.output[0] in g.outputs
    if shared:
        copy = onnx.NodeProto()
        copy.CopyFrom(dq)
        name = _fresh_name(g, dq.output[0])
        copy.output[0], copy.name = name, name
        g.producers[name], node.input[index] = copy, name
        pending.setdefault(node.output[0], []).append(copy)
        dq = copy
    return dq, shared


def _write_parameter(model, g, dq, index, values, copy=False):
    name = dq.input[index]
    if copy or g.uses.get(name, 0) != 1 or name in g.outputs:
        name = _fresh_name(g, name)
        model.graph.initializer.append(numpy_helper.from_array(values, name))
        g.inits[name], dq.input[index] = model.graph.initializer[-1], name
    else:
        g.inits[name].CopyFrom(numpy_helper.from_array(values, name))


def _apply_widening(model, g, layer, factor, pending, bias_gain=1.0):
    """Weight scales x `factor` (weights requantized), bias scale x `bias_gain` x factor (bias requantized)."""
    new_scale = (layer.s_w * factor).astype(np.float32)
    ratio = new_scale.astype(np.float64) / layer.s_w
    if (ratio != 1.0).any():
        weights = np.clip(np.rint(layer.weights.astype(np.float64) / ratio.reshape(layer.shape)), layer.qmin, layer.qmax)
        dq_w, shared = _own_dq(g, layer.node, 1, pending)
        _write_parameter(model, g, dq_w, 0, weights.astype(layer.weights.dtype), shared)
        stored_scale = new_scale[:1] if layer.scale_w.size == 1 else new_scale
        _write_parameter(model, g, dq_w, 1, stored_scale.reshape(layer.scale_w.shape), shared)
    if layer.dq_b is not None and ((ratio != 1.0).any() or bias_gain != 1.0):
        dq_b, shared = _own_dq(g, layer.node, 2, pending)
        original = numpy_helper.to_array(g.inits[dq_b.input[0]])
        new_scale_b = (layer.bias_scale * bias_gain * ratio).astype(np.float32)
        bias = np.clip(np.rint(layer.bias / new_scale_b.astype(np.float64)), INT32_MIN, INT32_MAX).astype(np.int32)
        _write_parameter(model, g, dq_b, 0, bias.reshape(original.shape), shared)
        old_scale = numpy_helper.to_array(g.inits[dq_b.input[1]])
        if old_scale.size == 1 and np.all(new_scale_b == new_scale_b[0]):
            new_scale_b = new_scale_b[:1].reshape(old_scale.shape)
        _write_parameter(model, g, dq_b, 1, new_scale_b, shared)
        if new_scale_b.size > 1:
            attrs = [a for a in dq_b.attribute if a.name != "axis"]
            del dq_b.attribute[:]
            dq_b.attribute.extend(attrs + [onnx.helper.make_attribute("axis", layer.bias_axis)])
            if len(dq_b.input) > 2 and dq_b.input[2]:
                zp = numpy_helper.to_array(g.inits[dq_b.input[2]])
                _write_parameter(model, g, dq_b, 2, np.zeros(new_scale_b.shape, dtype=zp.dtype), shared)


def _clamp_bits(layer, bits):
    rows = np.moveaxis(layer.weights, layer.axis, 0).reshape(len(layer.s_w), -1).astype(np.float64)
    return min(float(row_clamp_bits(np.abs(rows.sum(axis=1)), layer.act_bits).max()), bits)


def _weight_search(layer, peak, bits, n_samples, gain=1.0, float_reference=False):
    """Weight-scale search of `layer` with its activation scale times `gain`; None when nothing can saturate."""
    s_a = layer.s_a * gain
    weights = layer.weights.astype(np.float64) * layer.s_w.reshape(layer.shape)
    need = _search_bounds(peak, weights, layer.axis, s_a, layer.s_w, layer.qmax, layer.act_bits, bits, layer.qmin)
    if need is None or (need <= 1).all():
        if not float_reference:
            return None
        need = np.ones(layer.s_w.size)
    return WideningSearch(
        layer.node, weights, layer.axis, layer.s_w, s_a, layer.bias, 1.0, layer.qmax, need, bits,
        is_power_of_two(layer.s_w), per_tensor=layer.scale_w.size == 1, n_samples=n_samples,
        row_clamp=lambda sums, act_bits=layer.act_bits: row_clamp_bits(sums, act_bits),
        activation_range=layer.activation_range, qmin=layer.qmin,
        bias_scale=None if layer.bias_scale is None else layer.bias_scale * gain, float_reference=float_reference,
    )


def _plan_group(group, peaks, bits, n_samples):
    """Candidate activation gains of `group` with one weight search per MAC reader and gain; None if none saturates."""
    g_need = max(float(widening_needed(peaks[layer.node.output[0]], layer.s_a, layer.s_w,
                                       _clamp_bits(layer, bits)).max()) for layer in group.macs)
    if g_need <= 1.0:
        return None
    gains = candidate_gains(g_need, is_power_of_two(group.s_a))
    gains = np.unique((group.s_a * gains).astype(np.float32).astype(np.float64) / group.s_a)
    searches = [[_weight_search(layer, peaks[layer.node.output[0]], bits, n_samples, gain, float_reference=True)
                 for layer in group.macs] for gain in gains]
    noise = {tensor: RoundingNoise(group.s_a, low, high, gains, weight)
             for tensor, (weight, low, high) in group.noise.items()}
    return SimpleNamespace(group=group, gains=gains, searches=searches, noise=noise)


def _choose_gain(plan):
    """(index of the cheapest gain, weight factors of each MAC reader at that gain, costs) of a group plan."""
    costs = np.zeros(len(plan.gains))
    for noise in plan.noise.values():
        costs += noise.costs()
    factors = []
    for i, row in enumerate(plan.searches):
        try:
            factors.append([search.result() for search in row])
        except ValueError:
            factors.append(None)
            costs[i] = np.inf
            continue
        costs[i] += sum(search.score / search.channels for search in row)
    best = int(np.argmin(costs))  # first minimum: the smallest gain on ties
    return (best, factors[best], costs) if np.isfinite(costs[best]) else (None, None, costs)


def _widen_model(model, g, samples, input_name, bits):
    """Joint activation / weight widening per eligible group, weight widening alone for the other layers."""
    layers = []
    for node in g.mac_nodes:
        if is_supported(node):
            layer = _layer_parameters(g, node)
            if layer is not None:
                layers.append(layer)
            elif any(_is(g.producers[name], "DequantizeLinear")
                     for name in node.input[:2] if name in g.producers):
                logger.warning(f"Accumulator scale selection skipped for '{node.name}': unsupported QDQ parameters.")
    if not layers:
        return 0, 0
    groups = activation_groups(model, g, layers)
    taps = sorted({tensor for group in groups for tensor in group.noise})
    probe = CalibrationProbe(model, samples, input_name, extra_taps=taps, nodes=[layer.node for layer in layers])
    peaks = probe.peaks({layer.node.output[0]: layer.bias for layer in layers if layer.bias is not None})
    n_samples = len(samples)
    plans, feeds, grouped = [], [], set()
    for group in groups:
        plan = _plan_group(group, peaks, bits, n_samples)
        if plan is None:
            continue
        plans.append(plan)
        grouped.update(layer.node.output[0] for layer in group.macs)
        for row in plan.searches:
            feeds.extend((layer.node.input[0], search) for layer, search in zip(group.macs, row))
        feeds.extend(plan.noise.items())
    singles = []
    for layer in layers:
        if layer.node.output[0] in grouped:
            continue
        search = _weight_search(layer, peaks[layer.node.output[0]], bits, n_samples)
        if search is not None:
            singles.append((layer, search))
            feeds.append((layer.node.input[0], search))
    if not feeds:
        return 0, 0
    names = sorted({name for name, _ in feeds})
    for tensors in _shared_input_batches(probe, names, [consumer for _, consumer in feeds]):
        for name, consumer in feeds:
            consumer.add(tensors[name])

    pending, widened, activations = {}, set(), 0
    for plan in plans:
        best, factors, costs = _choose_gain(plan)
        group = plan.group
        if best is None:
            logger.warning(f"Accumulator range: no feasible scales for the activation '{group.names[0]}'; unchanged.")
            continue
        gain = float(plan.gains[best])
        if gain > 1.0:
            gain = apply_gain(g, group, gain)
            activations += 1
            logger.info(
                f"Accumulator range, activation scale '{group.names[0]}' ({len(group.names)} initializers): widened "
                f"by {np.log2(gain):.2f} bits for {', '.join(repr(layer.node.name) for layer in group.macs)} "
                f"(local cost {costs[0]:.3g} -> {costs[best]:.3g})."
            )
        for layer, factor in zip(group.macs, factors):
            if gain > 1.0 or (factor > 1).any():
                _apply_widening(model, g, layer, factor, pending, bias_gain=gain)
            if (factor > 1).any():
                widened.add(layer.node.output[0])
                logger.info(
                    f"Accumulator range, '{layer.node.name}': {int((factor > 1).sum())}/{factor.size} channels "
                    f"widened by up to {np.log2(factor.max()):.2f} bits (activation x{gain:g})."
                )
    for layer, search in singles:
        factor = search.result()
        if (factor > 1).any():
            _apply_widening(model, g, layer, factor, pending)
            widened.add(layer.node.output[0])
            logger.info(
                f"Accumulator range, '{layer.node.name}': {int((factor > 1).sum())}/{factor.size} channels "
                f"widened by up to {np.log2(factor.max()):.2f} bits."
            )
    if pending:
        nodes = []
        for node in model.graph.node:
            nodes.extend(pending.get(node.output[0], ()))
            nodes.append(node)
        del model.graph.node[:]
        model.graph.node.extend(nodes)
    return len(widened), activations


def correct_quantized_model(model: onnx.ModelProto, samples=None, input_name: str | None = None,
                            bits: float = CEILING_BITS, align: bool = True) -> AccumulatorRangeResult:
    """
    Correct a QDQ model in memory: analytical integer sign alignment (if `align`), then calibrated joint
    activation / weight widening of the residual risks. Only initializer values change.
    """
    if not np.isfinite(bits) or bits <= 0 or bits > CEILING_BITS:
        raise ValueError(f"Accumulator ceiling must be in (0, {CEILING_BITS}].")
    graph = _graph_view(model)
    aligned = _align_quantized_model(model, graph, samples, input_name) if align else 0
    widened = activations = 0
    if samples is not None and len(samples) and input_name:
        widened, activations = _widen_model(model, graph, samples, input_name, bits)
    else:
        logger.warning("Accumulator scale widening skipped: representative samples and an input name are required.")
    return AccumulatorRangeResult(aligned, widened, activations)


def install_pre_algorithm_correction(postproc_module, samples, input_name):
    """
    Run `correct_quantized_model` on Quark's QDQ model right before its post-quantization algorithms (AdaQuant),
    by wrapping `postproc_module.apply_post_quantization_algorithms`; the caller restores the module attribute.
    """
    original = postproc_module.apply_post_quantization_algorithms

    def _corrected(float_model, quant_model, *args, **kwargs):
        result = correct_quantized_model(quant_model, samples, input_name)
        logger.info(
            f"Accumulator range before the post-quantization algorithms: {result.aligned_layers} layers aligned, "
            f"{result.widened_activations} activation scales and {result.widened_layers} weight scales widened."
        )
        return original(float_model, quant_model, *args, **kwargs)

    postproc_module.apply_post_quantization_algorithms = _corrected


def optimize_accumulator_range(model_path: str, samples=None, input_name: str | None = None,
                               bits: float = CEILING_BITS, dry_run: bool = False) -> AccumulatorRangeResult:
    """One load/index/save: analytical signs first, then calibrated widening of residual risks."""
    return _correct_model(model_path, samples, input_name, bits, dry_run, align=True)


def _correct_model(model_path, samples, input_name, bits, dry_run, align):
    if not np.isfinite(bits) or bits <= 0 or bits > CEILING_BITS:
        raise ValueError(f"Accumulator ceiling must be in (0, {CEILING_BITS}].")
    if not align and (samples is None or not len(samples) or not input_name):
        logger.warning("Accumulator scale widening skipped: representative samples and an input name are required.")
        return AccumulatorRangeResult(0, 0)
    model = onnx.load(model_path)
    result = correct_quantized_model(model, samples, input_name, bits, align)
    if any(result) and not dry_run:
        onnx.save(model, model_path)
    return result


def limit_accumulator_range(model_path: str, bits: float = CEILING_BITS, dry_run: bool = False,
                            samples=None, input_name: str | None = None) -> int:
    """Compatibility entry point for calibrated widening alone; use `optimize_accumulator_range` for both fixes."""
    return _correct_model(model_path, samples, input_name, bits, dry_run, align=False).widened_layers