# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""
Activation-scale widening, searched jointly with the weight-scale widening of the layers it feeds.

The accumulation of a MAC row reaches about P / (s_a * s_w) integer units, against the clamp 2^L of `rule.py`.
Widening the weight scales by f lowers the accumulation by f, but also the integer row sums S, and with 16-bit
activations L = 16 + bitlen(S) falls by about log2(f): the ratio to the clamp barely moves, because s_w cancels.
Widening the activation scale by g leaves the integer weights, S and L unchanged and divides the accumulation by g.
The price is coarser activations for every reader of that scale; with 16-bit activations it is usually far below
the weight resolution lost by an equivalent weight widening.

Activation scales are changed per group: all the quantizers that must keep one scale, which are a QuantizeLinear and
the DequantizeLinear nodes reading it, the quantizers sharing a scale initializer, and the input and output of
scale-preserving operators (Reshape, Transpose, MaxPool, Concat...) when they already share one scale. Widening
the whole group keeps that equality, so the deployed graph gets no extra requantization.

A group is searched when one of its MAC readers exceeds its clamp at the current scales. For each candidate g,
every MAC reader runs the shared weight-scale search (`WideningSearch`) at s_a * g against a reference computed
from the unrounded input, and every other reader adds the relative rounding error of its input at g * s_a. The g
with the lowest total is kept (the smaller on ties), and g = 1 reproduces the weight-only search, so the joint
search never selects a higher local cost than weight widening alone. The chosen g multiplies the group scales;
the int32 bias of every MAC reader is requantized at its bias scale times g, so s_bias = s_a * s_w still holds.
Only initializer values change; the topology is the same.
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import onnx
from onnx import numpy_helper

from .sign_alignment import _is, _quantizer_params

# Operators whose output is a selection, copy or maximum of their input values; Concat and Split are included.
_SCALE_PRESERVING = (
    "Reshape", "Flatten", "Squeeze", "Unsqueeze", "Transpose", "MaxPool", "GlobalMaxPool", "Concat", "Slice",
    "Split", "Gather", "Identity", "Expand", "Tile", "Pad", "DepthToSpace", "SpaceToDepth",
)
STEPS_PER_BIT = 2  # candidates per bit of activation widening when the scales are not powers of 2


class RoundingNoise:
    """Relative error of re-rounding a tensor (already on the grid of `scale`) to `scale * g`, for each g."""

    chunk_size = 1 << 30  # no constraint on the shared batches

    def __init__(self, scale, low, high, gains, weight):
        self.scale, self.low, self.high, self.weight = float(scale), low, high, weight
        self.gains = np.asarray(gains, dtype=np.float64)
        self.errors, self.energy = np.zeros(self.gains.size), 0.0

    def add(self, x):
        x = np.asarray(x, dtype=np.float64)
        for i, gain in enumerate(self.gains):
            step = self.scale * gain
            rounded = np.clip(np.rint(x / step), self.low, self.high) * step
            self.errors[i] += float(np.sum((rounded - x) ** 2))
        self.energy += float(np.sum(x * x))

    def costs(self):
        return self.weight * self.errors / (self.energy + 1e-30)


def _consumers(model):
    consumers = defaultdict(list)
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            if name:
                consumers[name].append((node, index))
    return consumers


def _same(a, b):
    return a[0].size == b[0].size and a[1].size == b[1].size and np.array_equal(a[0], b[0]) and \
        np.array_equal(a[1], b[1])


def _int32_input(g, node):
    for name in node.input:
        dq = g.producers.get(name)
        if (dq is not None and _is(dq, "DequantizeLinear") and dq.input[0] in g.inits
                and g.inits[dq.input[0]].data_type == onnx.TensorProto.INT32):
            return True
    return False


def activation_groups(model, g, layers):
    """
    Groups of activation quantizers that can be widened together and feed at least one of `layers` (the
    MAC layers from `_layer_parameters`). Each group lists its scale initializers, its MAC readers and the
    tensors read by its other readers (for the rounding-noise term).
    """
    consumers = _consumers(model)
    by_output = {layer.node.output[0]: layer for layer in layers}
    parent, bad = {}, set()

    def find(name):
        parent.setdefault(name, name)
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def union(a, b):
        parent[find(a)] = find(b)

    dqs = []
    for node in model.graph.node:
        if not _is(node, "QuantizeLinear") or len(node.input) < 2 or node.input[0] in g.inits:
            continue
        name = node.input[1]
        find(name)
        q_params = _quantizer_params(g, node)
        readers = consumers.get(node.output[0], ())
        if (q_params is None or q_params[0].size != 1 or q_params[1].size != 1 or node.output[0] in g.outputs
                or g.uses.get(node.output[0], 0) != len(readers)):
            bad.add(name)
            continue
        for reader, index in readers:
            dq_params = _quantizer_params(g, reader, q_params[4]) if _is(reader, "DequantizeLinear") else None
            if index != 0 or dq_params is None or not _same(q_params, dq_params):
                bad.add(name)
                continue
            union(name, reader.input[1])
            dqs.append((reader, q_params))

    dq_params = {dq.output[0]: p for dq, p in dqs}
    for node in model.graph.node:
        if not _is(node, *_SCALE_PRESERVING):
            continue
        inputs = list(node.input) if node.op_type == "Concat" else node.input[:1]
        if not inputs or any(name not in dq_params for name in inputs):
            continue
        reference = dq_params[inputs[0]]
        quantizers = [reader for out in node.output if out for reader, index in consumers.get(out, ())
                      if index == 0 and _is(reader, "QuantizeLinear")]
        if not quantizers or any(not _same(dq_params[name], reference) for name in inputs):
            continue
        if any(_quantizer_params(g, q) is None or not _same(_quantizer_params(g, q), reference) for q in quantizers):
            continue
        anchor = g.producers[inputs[0]].input[1]
        for name in inputs[1:]:
            union(g.producers[name].input[1], anchor)
        for q in quantizers:
            union(q.input[1], anchor)

    members = defaultdict(lambda: SimpleNamespace(names=set(), dqs=[], quantizers=0, bad=False))
    for name in parent:
        group = members[find(name)]
        group.names.add(name)
        group.bad |= name in bad
    for node in model.graph.node:
        if (_is(node, "QuantizeLinear") and len(node.input) > 1 and node.input[1] in parent
                and node.input[0] not in g.inits):
            members[find(node.input[1])].quantizers += 1
    for dq, q_params in dqs:
        group = members[find(dq.input[1])]
        group.dqs.append((dq, q_params))
        group.quantizers += 1

    groups = []
    for root, group in members.items():
        if group.bad or not group.dqs:
            continue
        values = []
        for name in group.names:
            init = g.inits.get(name)
            if (init is None or name in g.outputs or name in g.inputs or init.data_type != onnx.TensorProto.FLOAT
                    or int(np.prod(init.dims)) != 1):
                break
            values.append(float(numpy_helper.to_array(init).reshape(-1)[0]))
        else:
            if len(set(values)) != 1 or sum(g.uses.get(n, 0) for n in group.names) != group.quantizers:
                continue
            found = _readers(g, consumers, group, find, root, by_output)
            if found is not None and found[0]:
                macs, noise = found
                groups.append(SimpleNamespace(names=sorted(group.names), s_a=values[0], macs=macs, noise=noise))
    return groups


def _readers(g, consumers, group, find, root, by_output):
    """(MAC layers, {tensor: (weight, low, high)}) reading the group, or None when one reader cannot be rescaled."""
    macs, noise, seen = [], {}, set()
    for dq, (scale, zero_point, qmin, qmax, _) in group.dqs:
        tensor = dq.output[0]
        readers = consumers.get(tensor, ())
        if g.uses.get(tensor, 0) != len(readers):
            return None
        bounds = (qmin - zero_point[0], qmax - zero_point[0])
        count = int(tensor in g.outputs)
        for node, index in readers:
            layer = by_output.get(node.output[0]) if node.output else None
            if layer is not None and index == 0 and layer.node.input[0] == tensor:
                if node.output[0] not in seen:
                    seen.add(node.output[0])
                    macs.append(layer)
            elif _is(node, *_SCALE_PRESERVING) and _internal(g, consumers, node, find, root):
                continue
            elif _int32_input(g, node):
                return None
            else:
                count += 1
        if count:
            weight = noise.get(tensor, (0,))[0] + count
            noise[tensor] = (weight, *bounds)
    return macs, noise


def _internal(g, consumers, node, find, root):
    """True when every output of `node` is only requantized by quantizers of the same group."""
    for out in node.output:
        if not out:
            continue
        readers = consumers.get(out, ())
        if out in g.outputs or g.uses.get(out, 0) != len(readers) or not readers:
            return False
        for reader, index in readers:
            if index != 0 or not _is(reader, "QuantizeLinear") or len(reader.input) < 2 or find(reader.input[1]) != root:
                return False
    return True


def candidate_gains(g_need, power_of_two):
    """Activation scale factors from 1 up to `g_need` (powers of 2 for Qmn scales)."""
    if g_need <= 1:
        return np.ones(1)
    bits = np.log2(g_need)
    steps = 1 if power_of_two else STEPS_PER_BIT
    count = int(np.ceil(steps * bits - 1e-9)) + 1
    gains = 2.0 ** (np.arange(count) / steps)
    return gains if power_of_two else np.minimum(gains, g_need)


def apply_gain(g, group, gain):
    """Multiply every scale initializer of `group` by `gain` (stored in float32); returns the stored factor."""
    stored = np.float32(group.s_a * gain)
    for name in group.names:
        init = g.inits[name]
        init.CopyFrom(numpy_helper.from_array(np.full(tuple(init.dims), stored, dtype=np.float32), name))
    return float(stored) / group.s_a
