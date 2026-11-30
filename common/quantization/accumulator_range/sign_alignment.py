# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""
Sign alignment of the Gemm / Conv weights, applied on the FLOAT model before quantization.

The NPU limits the accumulation of a layer at 2^L, with L set by S = max_r |sum of the weights of row r| and not
by T = max_r sum|w_r| (see `rule.py`). A layer whose rows have mixed signs has S << T and a clamp far below the
accumulation it can reach. L only depends on the largest S of the layer, so one row with all its weights of the
same sign (S = T) lifts the limit of every row.

Multiplying input channel i of the weights by s_i = +-1 leaves the function unchanged if the tensor that feeds
the layer is multiplied by the same s_i: (s_i x_i)(s_i w_ri) = x_i w_ri, for every row at once. The sign of an
input channel is carried by the layer that produces it, through the operators that commute with a sign:
  - BatchNormalization, Conv, Gemm: s_i multiplies (gamma_i, beta_i), or row i of the weights and bias i;
  - odd activations f(-z) = -f(z) (Tanh, Softsign, Erf) and linear operators (Identity, Dropout, AveragePool,
    GlobalAveragePool): nothing to change;
  - f(-z) = c - f(z) (Sigmoid, c = 1): the constant c goes into the bias of the consumer, since
    (-w_ri) f(-z_i) = w_ri f(z_i) - c w_ri, so b_r becomes b_r + c sum_{i flipped} w_ri.
A Relu cannot carry the sign: Relu(-z) is not -Relu(z).

The channels are signed with s_i = sign(sum of the quantized taps of channel i of the row with the largest
aligned sum). Per-row quantization scales do not change, so the quantized model keeps its resolution.

Safety, whatever the architecture. The decision is purely analytical (no calibration data): an
alignment is only applied when the graph proves that it leaves the outputs unchanged, otherwise the layer is
left as it is and its accumulation is handled by the scale widening (`scale_widening.py`). A sign is only carried
along a chain that belongs to the aligned layer alone: every tensor between the producer and the consumer has
exactly one reader (the bodies of If / Loop / Scan, which can read it implicitly, count as readers) and is not an
output of the network, every operator is a standard ONNX one (QuantizeLinear / DequantizeLinear also in the
com.microsoft operator domain, used for 16-bit tensors) read through its first input and first output, the pooling
operators only stand on a channel-first (Conv) chain, and the modified parameters are constant initializers with
one reader and the expected per-channel shape (not overridable graph inputs). Anything else (fan-out to several
branches, skip / residual Add, Concat, Split, Reshape, Transpose, Relu, custom operators...) stops the walk.
On the quantized model, Q(-v) = -Q(v) also requires that no QuantizeLinear of the path clips -v: the range of every
tensor of the path is bounded by interval arithmetic (quantization grid of the producer input, its weights and
bias, monotonic odd activations) and the alignment is only applied when the bound proves that nothing is clipped.

Safety net. The analysis is the guarantee; an inference check guards the implementation against unexpected graph
patterns. The outputs of the network before and after the alignments are compared on fixed-seed synthetic inputs
(plus a few representative samples when the caller already has them; none are loaded for this check). A group of
alignments that changes the outputs is split in halves until every faulty alignment is isolated and reverted; when
the check cannot run (unsupported input type or operator), no alignment is applied. A finite set of inputs detects
errors but does not prove equivalence for every input.
"""

from __future__ import annotations

import math
from collections import Counter
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from quark.common.utils.log import ScreenLogger

from .rule import CEILING_BITS, clamp_bits

logger = ScreenLogger(__name__)

_ODD_ACTIVATIONS = {"Tanh": 0.0, "Softsign": 0.0, "Erf": 0.0, "Sigmoid": 1.0}  # f(-z) = c - f(z)
_LINEAR = {"Identity", "Dropout", "GlobalAveragePool", "AveragePool"}
_POOLS = {"GlobalAveragePool", "AveragePool"}  # they average the axes after axis 1, so need channels on axis 1
_STANDARD_DOMAINS = ("", "ai.onnx")
# Operator domain (not a platform): 16-bit Q / DQ are written in it, with the same definition as the standard ones.
_QDQ_DOMAINS = _STANDARD_DOMAINS + ("com.microsoft",)


def _attrs(node) -> dict:
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def _is(node, *op_types) -> bool:
    """True for a standard ONNX `node` of one of `op_types` (Q / DQ: also the com.microsoft ones)."""
    domains = _QDQ_DOMAINS if node.op_type in ("QuantizeLinear", "DequantizeLinear") else _STANDARD_DOMAINS
    return node.op_type in op_types and node.domain in domains


def _no_padding(node) -> bool:
    attrs = _attrs(node)
    return not any(attrs.get("pads", [])) and attrs.get("auto_pad", b"NOTSET") in (b"NOTSET", b"VALID")


def _read_names(graph):
    """Every tensor name read in `graph`, with the implicit reads of the bodies of If / Loop / Scan."""
    for node in graph.node:
        yield from node.input
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                bodies = [attr.g]
            elif attr.type == onnx.AttributeProto.GRAPHS:
                bodies = list(attr.graphs)
            else:
                continue
            for body in bodies:
                yield from _read_names(body)
                yield from (o.name for o in body.output)


def _graph_view(model):
    """Shared graph index: constant initializers, readers, exposed tensors, producers and MAC candidates."""
    graph = model.graph
    inputs = {i.name for i in graph.input}
    return SimpleNamespace(
        inits={i.name: i for i in graph.initializer if i.name not in inputs},
        uses=Counter(name for name in _read_names(graph) if name),
        inputs=inputs,
        outputs={o.name for o in graph.output},
        producers={o: n for n in graph.node for o in n.output if o},
        mac_nodes=[n for n in graph.node if _is(n, "Conv", "Gemm", "MatMul") and len(n.input) >= 2],
    )


def _chain_step(g, name, pools_allowed):
    """Node producing `name` when `name` only feeds the chain being walked, else None."""
    producer = g.producers.get(name)
    if producer is None or g.uses.get(name, 0) != 1 or name in g.outputs or name != producer.output[0]:
        return None
    if _is(producer, "Dropout") and len(producer.input) > 2 and producer.input[2]:
        return None  # training_mode input: random mask
    if _is(producer, *_POOLS) and not pools_allowed:
        return None
    return producer


def _vector_axis(g, name, n_channels, allow_row=False):
    """Channel axis of the per-channel constant `name` ([n], or [1, n] for a Gemm bias), else None."""
    if name not in g.inits or g.uses.get(name, 0) != 1 or name in g.outputs:
        return None
    dims = list(g.inits[name].dims)
    if dims == [n_channels]:
        return 0
    return 1 if allow_row and dims == [1, n_channels] else None


def _weight_has_channels(g, name, axis, n_channels) -> bool:
    if name not in g.inits or g.uses.get(name, 0) != 1 or name in g.outputs:
        return False
    dims = g.inits[name].dims
    return len(dims) >= 2 and len(dims) > axis and dims[axis] == n_channels


# ---------------------------------------------------------------------------------------------------------------------
# Float model
# ---------------------------------------------------------------------------------------------------------------------

def _consumer(g, node):
    """(weight name, row axis, channel axis, bias name or None) of a Gemm / Conv that can be aligned, else None."""
    attrs = _attrs(node)
    if _is(node, "Gemm"):
        if attrs.get("transA", 0) or attrs.get("alpha", 1.0) != 1.0:
            return None
        row_axis, channel_axis = (0, 1) if attrs.get("transB", 0) else (1, 0)
    elif _is(node, "Conv"):
        if attrs.get("group", 1) != 1:
            return None
        row_axis, channel_axis = 0, 1
    else:
        return None
    if len(node.input) < 2:
        return None
    weight = node.input[1]
    if weight not in g.inits or g.uses.get(weight, 0) != 1 or weight in g.outputs:
        return None
    return weight, row_axis, channel_axis, (node.input[2] if len(node.input) > 2 and node.input[2] else None)


def _sign_source(g, name, pools_allowed):
    """Walk up from tensor `name` to the layer that produces it; (producer, constant c) or None."""
    constant, activations, pools = 0.0, 0, []
    while True:
        producer = _chain_step(g, name, pools_allowed)
        if producer is None:
            return None
        if _is(producer, *_ODD_ACTIVATIONS):
            activations += 1
            constant = _ODD_ACTIVATIONS[producer.op_type]
            if activations > 1 or (constant and any(_attrs(p).get("ceil_mode", 0) for p in pools)):
                return None  # a pool between c - f and the consumer must average whole windows only
        elif _is(producer, "AveragePool"):
            if not _no_padding(producer):
                return None
            pools.append(producer)
        elif not _is(producer, *_LINEAR):
            return (producer, constant) if _is(producer, "BatchNormalization", "Conv", "Gemm") else None
        name = producer.input[0]


def _producer_params(g, producer, n_channels):
    """[(initializer name, channel axis)] to multiply by the signs to flip the outputs of `producer`, else None."""
    bias = producer.input[2] if len(producer.input) > 2 and producer.input[2] else None
    if len(producer.input) < 2:
        return None
    if _is(producer, "BatchNormalization"):
        axes = [_vector_axis(g, producer.input[1], n_channels), _vector_axis(g, bias, n_channels) if bias else None]
        return None if None in axes else [(producer.input[1], axes[0]), (bias, axes[1])]
    is_gemm = _is(producer, "Gemm")
    weight_axis = (0 if _attrs(producer).get("transB", 0) else 1) if is_gemm else 0
    if not _weight_has_channels(g, producer.input[1], weight_axis, n_channels):
        return None
    if is_gemm and len(g.inits[producer.input[1]].dims) != 2:
        return None
    params = [(producer.input[1], weight_axis)]
    if bias:
        bias_axis = _vector_axis(g, bias, n_channels, allow_row=is_gemm)
        if bias_axis is None:
            return None
        params.append((bias, bias_axis))
    return params


def _scale_axis(inits, name, axis, factors):
    array = numpy_helper.to_array(inits[name])
    shape = [1] * array.ndim
    shape[axis] = -1
    inits[name].CopyFrom(numpy_helper.from_array((array * factors.reshape(shape)).astype(array.dtype), name))


def _float_plans(g, model, act_bits, weight_bits):
    x_range = 2.0 ** act_bits - 1.0
    qmax_w = 127.0 if weight_bits <= 8 else 32767.0
    plans = []
    for node in model.graph.node:
        target = _consumer(g, node)
        if target is None:
            continue
        weight_name, row_axis, channel_axis, bias_name = target
        weights = numpy_helper.to_array(g.inits[weight_name])
        if weights.ndim < 2:
            continue
        blocks = np.moveaxis(weights.astype(np.float64), (row_axis, channel_axis), (0, 1))
        n_rows, n_channels = blocks.shape[:2]
        blocks = blocks.reshape(n_rows, n_channels, -1)
        scale = np.maximum(np.abs(blocks).max(axis=(1, 2)), 1e-30) / qmax_w
        q = np.rint(blocks / scale[:, None, None])
        taps = q.sum(axis=2)  # [rows, channels]: integer sum of the taps of every input channel of every row
        level = clamp_bits(np.abs(taps.sum(axis=1)).max(), act_bits)
        if x_range * np.abs(q).sum(axis=(1, 2)).max() <= 2.0 ** min(level, CEILING_BITS):
            continue
        sign = np.where(taps[int(np.argmax(np.abs(taps).sum(axis=1)))] < 0, -1.0, 1.0)
        if (sign > 0).all() or clamp_bits(np.abs((taps * sign).sum(axis=1)).max(), act_bits) <= level:
            continue
        source = _sign_source(g, node.input[0], pools_allowed=node.op_type == "Conv")
        params = _producer_params(g, source[0], n_channels) if source else None
        if params is None:
            continue
        if source[1]:
            attrs = _attrs(node)
            if (bias_name is None or _vector_axis(g, bias_name, n_rows) is None
                    or (node.op_type == "Conv" and not _no_padding(node))
                    or (node.op_type == "Gemm" and attrs.get("beta", 1.0) != 1.0)):
                continue
        plans.append(SimpleNamespace(weight=weight_name, row_axis=row_axis, channel_axis=channel_axis, sign=sign,
                                     bias=bias_name, constant=source[1], params=params))
    return plans


def _apply_float_plan(inits, plan):
    if plan.constant:
        weights = numpy_helper.to_array(inits[plan.weight]).astype(np.float64)
        blocks = np.moveaxis(weights, (plan.row_axis, plan.channel_axis), (0, 1))
        correction = plan.constant * blocks[:, plan.sign < 0].reshape(blocks.shape[0], -1).sum(axis=1)
        bias = numpy_helper.to_array(inits[plan.bias])
        inits[plan.bias].CopyFrom(numpy_helper.from_array((bias + correction).astype(bias.dtype), plan.bias))
    _scale_axis(inits, plan.weight, plan.channel_axis, plan.sign)
    for name, axis in plan.params:
        _scale_axis(inits, name, axis, plan.sign)


_CHECK_SEED = 1105
_CHECK_RTOL = 1e-4  # relative to the largest magnitude of each output over the check inputs
_CHECK_REAL_SAMPLES = 4
_CHECK_TYPES = (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE)


def _check_feeds(model, samples=None, input_name=None):
    """Fixed-seed synthetic feeds (plus up to `_CHECK_REAL_SAMPLES` given samples), or None if they cannot be built."""
    initializers = {i.name for i in model.graph.initializer}
    specs = []
    for value in model.graph.input:
        if value.name in initializers:
            continue
        tensor = value.type.tensor_type
        if not value.type.HasField("tensor_type") or tensor.elem_type not in _CHECK_TYPES:
            return None
        shape = [d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else 1 for d in tensor.shape.dim]
        specs.append((value.name, shape, onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type)))
    if not specs:
        return None
    rng = np.random.default_rng(_CHECK_SEED)
    patterns = (  # signed, one-signed, constant, sparse and large values reach the odd / clipping regions
        lambda s: rng.standard_normal(s), lambda s: 4.0 * rng.standard_normal(s), lambda s: rng.uniform(-1, 1, s),
        lambda s: np.abs(rng.standard_normal(s)), lambda s: -np.abs(rng.standard_normal(s)),
        lambda s: np.zeros(s), lambda s: np.full(s, 8.0), lambda s: np.full(s, -8.0),
        lambda s: 16.0 * rng.standard_normal(s) * (rng.random(s) < 0.1),
    )
    feeds = [{name: pattern(shape).astype(dtype) for name, shape, dtype in specs} for pattern in patterns]
    if samples is not None and len(samples) and len(specs) == 1 and specs[0][0] == input_name:
        _, shape, dtype = specs[0]
        for index in np.unique(np.linspace(0, len(samples) - 1, _CHECK_REAL_SAMPLES, dtype=int)):
            sample = np.asarray(samples[index])
            if sample.size == int(np.prod(shape)):
                feeds.append({input_name: sample.reshape(shape).astype(dtype)})
    return feeds


def _run_outputs(model, feeds):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 3
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return [[np.asarray(o) for o in session.run(None, feed)] for feed in feeds]


def _same_outputs(reference, candidate, scales):
    for ref_outputs, outputs in zip(reference, candidate):
        for ref, out, scale in zip(ref_outputs, outputs, scales):
            if ref.shape != out.shape or ref.dtype != out.dtype:
                return False
            if ref.dtype.kind != "f":
                if not np.array_equal(ref, out):
                    return False
                continue
            finite = np.isfinite(ref)
            if not np.array_equal(finite, np.isfinite(out)) or \
                    not np.array_equal(ref[~finite], out[~finite], equal_nan=True):
                return False
            if np.abs(ref[finite].astype(np.float64) - out[finite]).max(initial=0.0) > _CHECK_RTOL * scale:
                return False
    return True


def _keep_verified(model, plans, apply, touched, feeds, stage):
    """
    Apply `plans` to `model` and keep those whose network outputs match the original ones on `feeds`. A failing
    group is reverted and split in halves, so only the faulty alignments are dropped. Returns the kept plans.
    """
    if not plans:
        return []
    if feeds is None:
        logger.warning(f"Sign alignment ({stage}) skipped: the output check cannot build inputs for this model.")
        return []
    try:
        reference = _run_outputs(model, feeds)
    except Exception as exc:
        logger.warning(f"Sign alignment ({stage}) skipped: the output check cannot run this model ({exc}).")
        return []
    scales = [max(max((float(np.abs(r[i][np.isfinite(r[i])]).max(initial=0.0)) for r in reference
                       if r[i].dtype.kind == "f"), default=0.0), np.finfo(np.float32).tiny)
              for i in range(len(reference[0]))]
    inits = {i.name: i for i in model.graph.initializer}
    kept, rejected, pending = [], 0, [list(plans)]
    while pending:
        group = pending.pop()
        snapshot = {}
        for plan in group:
            for name in touched(plan):
                if name not in snapshot:
                    snapshot[name] = onnx.TensorProto()
                    snapshot[name].CopyFrom(inits[name])
        for plan in group:
            apply(inits, plan)
        try:
            same = _same_outputs(reference, _run_outputs(model, feeds), scales)
        except Exception:
            same = False
        if same:
            kept.extend(group)
            continue
        for name, tensor in snapshot.items():
            inits[name].CopyFrom(tensor)
        if len(group) == 1:
            rejected += 1
        else:
            pending.extend((group[len(group) // 2:], group[:len(group) // 2]))
    if rejected:
        logger.warning(f"Sign alignment ({stage}): {rejected} alignment(s) changed the network outputs on the "
                       "check inputs and were reverted.")
    return kept


def _float_touched(plan):
    return [plan.weight, *([plan.bias] if plan.constant else []), *(name for name, _ in plan.params)]


def fix_accumulator_range(model_path: str, out_path: str | None = None, dry_run: bool = False,
                          act_bits: int = 8, weight_bits: int = 8) -> int:
    """
    Align the weight signs of every Gemm / Conv (group 1) whose accumulation can reach the NPU clamp (see the module
    docstring), when the sign can be carried by the layer that feeds it.

    Only the layers where the alignment raises the clamp level are modified. The weights are quantized per row at
    their natural scale on `weight_bits` bits to count the integer sums, the activations have `act_bits` bits.
    Every alignment passes the output check of the module docstring before being kept.
    The model is saved to `out_path` (default: `model_path`) when something changed; `dry_run=True` only counts
    the candidates. Returns the number of Gemm / Conv layers modified (or that would be).

    The alignments are independent and their order does not matter: every modified parameter belongs to one chain,
    and a layer that is both a consumer (its columns) and a producer (its rows) gets products of signs.
    """
    model = onnx.load(model_path)
    plans = _float_plans(_graph_view(model), model, act_bits, weight_bits)
    plans = _keep_verified(model, plans, _apply_float_plan, _float_touched, _check_feeds(model), "float model")
    if plans and not dry_run:
        onnx.save(model, out_path or model_path)
    return len(plans)


# ---------------------------------------------------------------------------------------------------------------------
# Quantized (QDQ) model: same alignment on the integer weights, after AdaQuant
# ---------------------------------------------------------------------------------------------------------------------

_MONOTONIC_ODD = {  # f(-z) = -f(z), increasing: [lo, hi] -> [f(lo), f(hi)]
    "Tanh": np.tanh,
    "Softsign": lambda x: x / (1.0 + np.abs(x)),
    "Erf": np.vectorize(math.erf, otypes=[np.float64]),
}
_QDQ_PASS = {"QuantizeLinear", "DequantizeLinear"} | set(_MONOTONIC_ODD) | _LINEAR
_INT_TYPES = {
    onnx.TensorProto.INT8: (-128, 127), onnx.TensorProto.UINT8: (0, 255),
    onnx.TensorProto.INT16: (-32768, 32767), onnx.TensorProto.UINT16: (0, 65535),
}
_INT_MIN = {onnx.TensorProto.INT8: -128, onnx.TensorProto.INT16: -32768}
_FLOAT32_EPS = 2.0 ** -23  # twice the unit roundoff: bound of the float32 accumulation error per term


def _zero(g, name) -> bool:
    """True when the optional zero point `name` is absent or a constant equal to 0."""
    return not name or (name in g.inits and not np.any(numpy_helper.to_array(g.inits[name])))


def _int_weight(g, name):
    """(DequantizeLinear node, integer initializer name) that produce the constant `name` (zero point 0), else None."""
    dq = g.producers.get(name)
    if dq is None or not _is(dq, "DequantizeLinear") or g.uses.get(name, 0) != 1 or name in g.outputs:
        return None
    if dq.input[0] not in g.inits or g.uses.get(dq.input[0], 0) != 1 or dq.input[0] in g.outputs:
        return None
    if g.inits[dq.input[0]].data_type not in (onnx.TensorProto.INT8, onnx.TensorProto.INT16):
        return None
    if not _zero(g, dq.input[2] if len(dq.input) > 2 else ""):
        return None
    return dq, dq.input[0]


def _weight_axes(node, ndim):
    """(input-channel axis, output-channel axis) of the weights of a Conv / Gemm / MatMul."""
    if node.op_type == "Conv":
        return 1, 0
    if node.op_type == "Gemm":
        return (1, 0) if _attrs(node).get("transB", 0) else (0, 1)
    return ndim - 2, ndim - 1


def _quantized_source(g, name, pools_allowed):
    """Walk up from `name` through Q / DQ, odd and linear operators: (producer Conv / Gemm / MatMul, path) or None."""
    path = []
    while True:
        node = _chain_step(g, name, pools_allowed)
        if node is None:
            return None
        if _is(node, "Conv", "Gemm", "MatMul"):
            return node, path[::-1]  # path from the producer down to the consumer
        if not _is(node, *_QDQ_PASS) or (_is(node, "AveragePool") and not _no_padding(node)):
            return None
        path.append(node)
        name = node.input[0]


def _quantizer_params(g, node, data_type=None):
    """
    (scale, zero point, qmin, qmax) of a Q / DQ with constant parameters, else None. The integer type is the one
    of the zero point, else `output_dtype` (Q), else `data_type` (type known from the previous Q), else uint8 (Q).
    """
    attrs = _attrs(node)
    if attrs.get("block_size", 0) or len(node.input) < 2 or node.input[1] not in g.inits:
        return None
    scale = numpy_helper.to_array(g.inits[node.input[1]]).astype(np.float64).reshape(-1)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        return None
    if len(node.input) > 2 and node.input[2]:
        if node.input[2] not in g.inits:
            return None
        zp_init = g.inits[node.input[2]]
        zero_point, data_type = numpy_helper.to_array(zp_init).astype(np.float64).reshape(-1), zp_init.data_type
    else:
        zero_point = np.zeros(1)
        if _is(node, "QuantizeLinear"):
            data_type = attrs.get("output_dtype", 0) or onnx.TensorProto.UINT8
    if data_type not in _INT_TYPES or zero_point.size not in (1, scale.size):
        return None
    return scale, zero_point, *_INT_TYPES[data_type], data_type


def _per_channel(values, n_channels, per_channel_ok):
    """`values` (size 1 or one per channel) broadcast to the n channels, else None."""
    if values.size == 1:
        return np.full(n_channels, float(values[0]))
    return values.astype(np.float64) if per_channel_ok and values.size == n_channels else None


def _channel_axis_ok(producer, node) -> bool:
    """True when the per-channel axis of the Q / DQ `node` is the channel axis of the output of `producer`."""
    axis = _attrs(node).get("axis", 1)
    return (producer.op_type == "Conv" and axis == 1) or (producer.op_type == "Gemm" and axis in (1, -1))


def _dequantized(g, name, n_channels, axis=None):
    """Float values of the constant `name`, dequantized (zero point 0) when a DQ produces it, else None."""
    dq = g.producers.get(name)
    if dq is None:
        return numpy_helper.to_array(g.inits[name]).astype(np.float64) if name in g.inits else None
    if (not _is(dq, "DequantizeLinear") or dq.input[0] not in g.inits or _attrs(dq).get("block_size", 0)
            or len(dq.input) < 2 or dq.input[1] not in g.inits or not _zero(g, dq.input[2] if len(dq.input) > 2 else "")):
        return None
    values = numpy_helper.to_array(g.inits[dq.input[0]]).astype(np.float64)
    scale = numpy_helper.to_array(g.inits[dq.input[1]]).astype(np.float64).reshape(-1)
    if scale.size == 1:
        return values * scale[0]
    dq_axis = _attrs(dq).get("axis", 1) % values.ndim if axis is None else axis
    if values.shape[dq_axis] != scale.size:
        return None
    shape = [1] * values.ndim
    shape[dq_axis] = -1
    return values * scale.reshape(shape)


def _producer_range(g, producer, out_axis, n_channels):
    """
    Bounds [lo, hi] of every output channel of `producer`, from the quantization grid of its input, its weights and
    its bias, with the float32 accumulation error; None when its input is not a DQ with constant parameters.
    """
    attrs = _attrs(producer)
    if attrs.get("transA", 0) or attrs.get("alpha", 1.0) != 1.0 or attrs.get("beta", 1.0) != 1.0:
        return None
    x_dq = g.producers.get(producer.input[0])
    if x_dq is None or not _is(x_dq, "DequantizeLinear"):
        return None
    previous = g.producers.get(x_dq.input[0])
    known = _quantizer_params(g, previous) if previous is not None and _is(previous, "QuantizeLinear") else None
    params = _quantizer_params(g, x_dq, known[4] if known else None)
    if params is None:
        return None
    scale, zero_point, qmin, qmax, _ = params
    grid = np.concatenate([(qmin - zero_point) * scale, (qmax - zero_point) * scale])
    x_lo, x_hi = min(grid.min(), 0.0), max(grid.max(), 0.0)  # 0: padding of a Conv
    weights = _dequantized(g, producer.input[1], n_channels)
    if weights is None:
        return None
    rows = np.moveaxis(weights, out_axis, 0).reshape(n_channels, -1)
    positive, negative = np.clip(rows, 0, None).sum(axis=1), np.clip(rows, None, 0).sum(axis=1)
    lo, hi = positive * x_lo + negative * x_hi, positive * x_hi + negative * x_lo
    bias = np.zeros(n_channels)
    if len(producer.input) > 2 and producer.input[2]:
        bias = _dequantized(g, producer.input[2], n_channels, axis=0)
        if bias is None or bias.size != n_channels:
            return None
        bias = bias.reshape(-1)
    margin = (rows.shape[1] + 2) * _FLOAT32_EPS * ((positive - negative) * max(-x_lo, x_hi) + np.abs(bias))
    return lo + bias - margin, hi + bias + margin


def _path_is_exact(g, producer, path, bounds, flipped) -> bool:
    """
    True when negating the `flipped` output channels of `producer` negates them exactly at the end of `path`:
    no Q of the path can clip a negated value (Q(-v) = -Q(v), rounding half to even being odd) and every DQ uses
    the zero point of its Q. `bounds` = (lo, hi) of every output channel of `producer`.
    """
    lo, hi = bounds
    n_channels, is_int, zero_point, data_type = lo.size, False, None, None
    for node in path:
        if _is(node, "QuantizeLinear", "DequantizeLinear"):
            is_q = _is(node, "QuantizeLinear")
            if is_q == is_int:
                return False
            params = _quantizer_params(g, node, None if is_q else data_type)
            if params is None:
                return False
            ok = _channel_axis_ok(producer, node)
            scale, zp = _per_channel(params[0], n_channels, ok), _per_channel(params[1], n_channels, ok)
            if scale is None or zp is None:
                return False
            if is_q:
                low, high = params[2] - zp, params[3] - zp  # range of rint(v / scale)
                lo, hi = np.rint(lo / scale), np.rint(hi / scale)
                if (lo[flipped] < np.maximum(low, -high)[flipped]).any() or \
                        (hi[flipped] > np.minimum(high, -low)[flipped]).any():
                    return False
                lo, hi, zero_point, data_type = np.clip(lo, low, high), np.clip(hi, low, high), zp, params[4]
            else:
                if not np.array_equal(zp, zero_point):
                    return False
                lo, hi = lo * scale, hi * scale
            is_int = is_q
        elif node.op_type in _MONOTONIC_ODD:
            if is_int:
                return False
            lo, hi = _MONOTONIC_ODD[node.op_type](lo), _MONOTONIC_ODD[node.op_type](hi)
        elif is_int:
            return False  # pools, Identity, Dropout on float tensors only
    return not is_int


def _producer_bias(g, producer, n_channels, flipped):
    """(constant bias name or None, its channel axis) of `producer`, or False when it cannot be negated."""
    if len(producer.input) < 3 or not producer.input[2]:
        return None, 0
    name, dq = producer.input[2], g.producers.get(producer.input[2])
    if dq is not None:
        if not _is(dq, "DequantizeLinear") or g.uses.get(name, 0) != 1 or \
                not _zero(g, dq.input[2] if len(dq.input) > 2 else ""):
            return False
        name = dq.input[0]
    axis = _vector_axis(g, name, n_channels, allow_row=producer.op_type == "Gemm")
    if axis is None:
        return False
    bias = numpy_helper.to_array(g.inits[name])
    if bias.dtype.kind == "i" and (np.take(bias, flipped, axis=axis) == np.iinfo(bias.dtype).min).any():
        return False
    return name, axis


def _quantized_plans(g, model):
    plans = []
    for node in g.mac_nodes:
        attrs = _attrs(node)
        if (node.op_type == "Conv" and attrs.get("group", 1) != 1) or (node.op_type == "Gemm" and attrs.get("transA", 0)):
            continue
        weight = _int_weight(g, node.input[1])
        x_dq = g.producers.get(node.input[0])
        if weight is None or x_dq is None or not _is(x_dq, "DequantizeLinear"):
            continue
        w_int = numpy_helper.to_array(g.inits[weight[1]]).astype(np.int64)
        if w_int.ndim < 2 or (node.op_type == "MatMul" and w_int.ndim != 2):
            continue
        in_axis, out_axis = _weight_axes(node, w_int.ndim)
        x_type = g.inits[x_dq.input[2]].data_type if len(x_dq.input) > 2 and x_dq.input[2] in g.inits \
            else onnx.TensorProto.UINT8
        act_bits = 8 if x_type in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8) else 16
        blocks = np.moveaxis(w_int, (out_axis, in_axis), (0, 1))
        taps = blocks.reshape(blocks.shape[0], blocks.shape[1], -1).sum(axis=2)
        level = clamp_bits(np.abs(taps.sum(axis=1)).max(), act_bits)
        worst = (2.0 ** act_bits - 1.0) * np.abs(taps).sum(axis=1).max()
        if worst <= 2.0 ** min(level, CEILING_BITS):
            continue
        sign = np.where(taps[int(np.argmax(np.abs(taps).sum(axis=1)))] < 0, -1, 1)
        if (sign > 0).all() or clamp_bits(np.abs((taps * sign).sum(axis=1)).max(), act_bits) <= level:
            continue
        flipped = np.flatnonzero(sign < 0)
        is_conv = node.op_type == "Conv"
        source = _quantized_source(g, node.input[0], pools_allowed=is_conv)  # from the DQ output: no fan-out
        if source is None:
            continue
        producer, path = source
        if (producer.op_type == "Conv") != is_conv or len(producer.input) < 2:
            continue
        p_weight = _int_weight(g, producer.input[1])
        if p_weight is None:
            continue
        p_int = numpy_helper.to_array(g.inits[p_weight[1]])
        if p_int.ndim < 2 or (producer.op_type != "Conv" and p_int.ndim != 2):
            continue
        p_out_axis = _weight_axes(producer, p_int.ndim)[1]
        if p_int.shape[p_out_axis] != taps.shape[1]:
            continue
        if (np.take(p_int, flipped, axis=p_out_axis) == _INT_MIN[g.inits[p_weight[1]].data_type]).any() or \
                (np.take(w_int, flipped, axis=in_axis) == _INT_MIN[g.inits[weight[1]].data_type]).any():
            continue  # -(-2^(n-1)) does not fit
        p_bias = _producer_bias(g, producer, taps.shape[1], flipped)
        if p_bias is False:
            continue
        bounds = _producer_range(g, producer, p_out_axis, taps.shape[1])
        if bounds is None or not _path_is_exact(g, producer, path, bounds, flipped):
            continue
        plans.append(SimpleNamespace(weight=weight[1], in_axis=in_axis, p_weight=p_weight[1], p_axis=p_out_axis,
                                     p_bias=p_bias[0], p_bias_axis=p_bias[1], flipped=flipped))
    return plans


def _negate(inits, name, axis, flipped):
    array = numpy_helper.to_array(inits[name]).copy()
    index = [slice(None)] * array.ndim
    index[axis] = flipped
    array[tuple(index)] = -array[tuple(index)]
    inits[name].CopyFrom(numpy_helper.from_array(array, name))


def _apply_quantized_plan(inits, plan):
    _negate(inits, plan.weight, plan.in_axis, plan.flipped)
    _negate(inits, plan.p_weight, plan.p_axis, plan.flipped)
    if plan.p_bias is not None:
        _negate(inits, plan.p_bias, plan.p_bias_axis, plan.flipped)


def _quantized_touched(plan):
    return [plan.weight, plan.p_weight, *([plan.p_bias] if plan.p_bias is not None else [])]


def _align_quantized_model(model, graph, samples=None, input_name=None):
    """
    Apply the analytical sign plans that pass the output check, using an existing graph view and without loading or
    saving the model. `samples` (with `input_name`) only adds a few representative inputs to the check.
    """
    plans = _quantized_plans(graph, model)
    plans = _keep_verified(model, plans, _apply_quantized_plan, _quantized_touched,
                           _check_feeds(model, samples, input_name) if plans else None, "quantized model")
    return len(plans)


def align_quantized_signs(model_path: str, dry_run: bool = False) -> int:
    """
    Sign alignment on a quantized QDQ model (after AdaQuant, whose new integer weights can have lost the alignment
    made on the float model): same rule as `fix_accumulator_range`, on the integer weights.

    Flipping input channel i of a layer L and the matching output row of the layer P that produces it is exact on
    the integer model: the weights are symmetric, the per-row scales do not depend on the sign, odd activations
    commute with the sign and Q(-v) = -Q(v) as long as -v is not clipped by the (possibly asymmetric) range of a
    QuantizeLinear on the path. That last condition is proved by interval arithmetic on the graph (see the module
    docstring); a layer is left as it is when it cannot be proved.

    It only flips rows of P, which changes neither |sum of a row| of P (so neither its clamp level nor its own
    alignment) nor |accumulation| of P (so neither its scale widening), nor the values P produces once its own
    inputs are aligned: the layers are independent, the choice of each layer is final and nothing is propagated
    further up the network.

    Returns the number of layers aligned (or that would be), after the output check of the module docstring.
    """
    model = onnx.load(model_path)
    count = _align_quantized_model(model, _graph_view(model))
    if count and not dry_run:
        onnx.save(model, model_path)
    return count
