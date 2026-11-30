# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""
Calibration-based selection of per-channel weight scales for local layer reconstruction.

Bias-range selection models signed int32 wraparound in integer inference kernels,
without accumulation saturation (`bits=inf`). When an NPU accumulator limit is
supplied, the MAC is saturated before adding the bias, as measured on the NPU.
The activation scale stays calibrated, and bias scales follow s_a * s_w * beta.

Widening s_w trades weight resolution for lower bias clipping or accumulation saturation. The candidates
are f = 2^(j / R), capped at the supplied analytical bias bound or calibration accumulation bound, with:

  - R = 1 when the scales are powers of 2 (Qmn): f = 1, 2, 4, ..., 2^ceil(log2 f_need);
  - R = `STEPS_PER_BIT` otherwise: a finer geometric grid, whose last candidate is f_need itself.

`choose_widening_factors` simulates the layer for every candidate (integer weights, integer accumulation saturated
at 2^bits, int32 bias) and keeps the factor whose output is the closest to the local float reference. The cost is robust to
outliers: for each candidate the error of every sample is averaged after dropping the worst `OUTLIER_FRACTION` of
the samples, then divided by the (equally trimmed) energy of the float output of the channel, so a few extreme
samples cannot decide the scale of a whole channel.

Cost: one pass over the calibration inputs. Distinct (candidate, channel) pairs and the reference are stacked as
extra output channels of one Conv / MatMul. Repeated endpoints are not simulated, and grouped convolutions reuse
their inputs rather than duplicating them for every candidate. `WideningSearch` also accepts batches directly so
several layers can share one graph-inference pass. Statistics retain running sums and only the trimmed tail
of each cost column, not all per-sample outputs.

An optional row-sum-to-clamp callback models a limit shared by all output channels. The search enumerates the
possible clamp levels and enforces that a selected row actually supplies that level; independently minimizing
channels without this constraint could lower the clamp of the whole layer. The result minimizes the stated
local cost over the supplied finite grid, not over all real scales or the outputs of the complete network.
"""

from __future__ import annotations

import math

import numpy as np
import onnx
import onnxruntime
from quark.onnx.utils.model_utils import register_custom_ops_library

INT32_MAX = 2.0 ** 31 - 1
INT32_MIN = -2.0 ** 31
OUTLIER_FRACTION = 0.001  # share of the calibration samples (at least one) ignored by the cost of a candidate
STEPS_PER_BIT = 8  # candidates per bit of widening when the scales are not powers of 2 (factor step 2^(1/8))
_CHUNK_ELEMENTS = 1 << 23  # float64 values of the stacked output processed at once (64 MB)
_INPUT_CACHE_BYTES = 64 << 20


class CalibrationProbe:
    """Fetch layer inputs and outputs on all calibration samples from one immutable model snapshot."""

    def __init__(self, model, samples, input_name, extra_taps=(), nodes=None):
        self.samples, self.input_name = samples, input_name
        self.nodes = list(nodes) if nodes is not None else [
            n for n in model.graph.node if len(n.input) > 1 and is_supported(n)]
        self.axes = {n.output[0]: 1 if n.op_type == 'Conv' else -1 for n in self.nodes}
        self.taps = {t for n in self.nodes for t in (n.output[0], n.input[0])}
        self.taps |= {input_name, *extra_taps, *(o.name for o in model.graph.output)}
        probe = onnx.ModelProto()
        probe.CopyFrom(model)
        existing = {o.name for o in probe.graph.output}
        probe.graph.output.extend(
            onnx.helper.make_empty_tensor_value_info(t)
            for t in sorted(self.taps - existing - {input_name})
        )
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        register_custom_ops_library(options)
        self._session = onnxruntime.InferenceSession(
            probe.SerializeToString(), options, providers=['CPUExecutionProvider'])
        input_info = next((i for i in model.graph.input if i.name == input_name), None)
        if input_info is None:
            raise ValueError(f"Calibration input '{input_name}' is not a model input.")
        dims = input_info.type.tensor_type.shape.dim
        self._batch = 1 if dims and dims[0].dim_value == 1 else None
        self._cache_key, self._cache = None, None
        self._run_options = onnxruntime.RunOptions()
        self._run_options.only_execute_path_to_fetches = True

    def resolve(self, name):
        """Resolve a layer tensor name before or after Q/DQ insertion."""
        for suffix in ("_DequantizeLinear_Output", "_QuantizeLinear_Input"):
            if name in self.taps:
                return name
            if name.endswith(suffix) and name[:-len(suffix)] in self.taps:
                return name[:-len(suffix)]
        return name if name in self.taps else None

    def _run(self, chunk, names):
        feed = np.concatenate([np.asarray(s, dtype=np.float32) for s in chunk], axis=0)
        fetched = [n for n in names if n != self.input_name]
        values = dict(zip(fetched, self._session.run(fetched, {self.input_name: feed}, self._run_options))) if fetched else {}
        values[self.input_name] = feed
        return [values[n] for n in names]

    def _batch_size(self):
        if self._batch is None:
            self._batch = 1
            few = min(4, len(self.samples))
            if few > 1:
                names = sorted(self.taps)
                try:
                    together = self._run(self.samples[:few], names)
                    alone = [self._run(self.samples[i:i + 1], names) for i in range(few)]
                except (onnxruntime.capi.onnxruntime_pybind11_state.InvalidArgument,
                        onnxruntime.capi.onnxruntime_pybind11_state.Fail) as err:
                    print(f"[INFO] : Calibration batching unavailable; using individual samples ({err}).")
                else:
                    for j, tensor in enumerate(together):
                        parts = [a[j] for a in alone]
                        if not tensor.ndim or any(p.ndim != tensor.ndim or p.shape[1:] != tensor.shape[1:]
                                                  for p in parts):
                            break
                        expected = np.concatenate(parts)
                        if tensor.shape != expected.shape or not np.allclose(
                                tensor, expected, rtol=1e-4, atol=1e-4 * max(float(np.abs(tensor).max()), 1.0)):
                            break
                    else:
                        self._batch = 256
        return self._batch

    def batches(self, names):
        key = tuple(names)
        if key == self._cache_key:
            yield from self._cache
            return
        size = self._batch_size()
        cached, nbytes = ([] if len(names) == 1 else None), 0
        for start in range(0, len(self.samples), size):
            values = self._run(self.samples[start:start + size], names)
            if cached is not None:
                nbytes += sum(v.nbytes for v in values)
                if nbytes <= _INPUT_CACHE_BYTES:
                    cached.append(values)
                else:
                    cached = None
            yield values
        if len(names) == 1:
            self._cache_key, self._cache = (key, cached) if cached is not None else (None, None)

    def peaks(self, biases=None):
        """MAC peaks, excluding the supplied constant biases (which are added after the NPU clamp)."""
        peaks = {}
        names = list(self.axes)
        for outputs in self.batches(names):
            for name, out in zip(names, outputs):
                axis = self.axes[name] % out.ndim
                out = out.astype(np.float64)
                if biases is not None and name in biases:
                    shape = [1] * out.ndim
                    shape[axis] = -1
                    out = out - np.asarray(biases[name]).reshape(shape)
                peak = np.abs(out).max(axis=tuple(a for a in range(out.ndim) if a != axis)).astype(np.float64)
                peaks[name] = np.maximum(peaks[name], peak) if name in peaks else peak
        return peaks


def calibration_probe(quantizer, calibration=None):
    """Reuse one calibration snapshot for scale decisions during this quantization call."""
    if calibration is None:
        calibration = getattr(type(quantizer), "_scale_calibration", None)
    if calibration is None:
        raise ValueError("Calibration-based scale selection requires a nonempty calibration data reader.")
    if not hasattr(quantizer, "_scale_probe"):
        model = getattr(quantizer, "_scale_probe_model", quantizer.model.model)
        quantizer._scale_probe = CalibrationProbe(model, *calibration)
    return quantizer._scale_probe


def _attributes(node) -> dict:
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def _forward(node, x: np.ndarray, w: np.ndarray, groups: int | None = None) -> np.ndarray:
    """Output of the Conv / Gemm / MatMul `node` (without bias) for the inputs `x` (leading batch axis)."""
    attrs = _attributes(node)
    if node.op_type == 'Conv':
        import torch
        import torch.nn.functional as F

        dims = x.ndim - 2
        pads = attrs.get('pads', [0] * 2 * dims)
        t = torch.from_numpy(np.ascontiguousarray(x))
        if any(pads):
            t = F.pad(t, [p for i in reversed(range(dims)) for p in (pads[i], pads[i + dims])])
        conv = (F.conv1d, F.conv2d, F.conv3d)[dims - 1]
        out = conv(t, torch.from_numpy(np.ascontiguousarray(w)), None, stride=attrs.get('strides', [1] * dims),
                   dilation=attrs.get('dilations', [1] * dims), groups=groups or attrs.get('group', 1))
        return out.numpy()
    if node.op_type == 'Gemm' and attrs.get('transB', 0):
        w = w.T
    return np.matmul(x, w)


def is_supported(node) -> bool:
    """Whether the layer can be simulated (no auto padding, no transposed or scaled Gemm input)."""
    if node.domain not in ("", "ai.onnx"):
        return False
    attrs = _attributes(node)
    if node.op_type == 'Conv':
        return attrs.get('auto_pad', b'NOTSET') in (b'NOTSET', 'NOTSET')
    if node.op_type == 'Gemm':
        return not attrs.get('transA', 0) and attrs.get('alpha', 1.0) == 1.0 and attrs.get('beta', 1.0) == 1.0
    return node.op_type == 'MatMul'


def is_power_of_two(scale) -> bool:
    """Whether all the scales are powers of 2 (Qmn)."""
    scale = np.asarray(scale, dtype=np.float64)
    return bool(np.all(scale > 0)) and np.allclose(np.log2(scale), np.round(np.log2(scale)))


def candidate_factors(f_need: np.ndarray, power_of_two: bool, steps_per_bit: int = STEPS_PER_BIT) -> np.ndarray:
    """Candidate factors, shape (candidates, channels): 2^(j / R) capped at the factor each channel needs."""
    f_need = np.asarray(f_need, dtype=np.float64)
    if not f_need.size or not np.isfinite(f_need).all() or (f_need <= 0).any() or steps_per_bit < 1:
        raise ValueError("Scale search needs finite positive bounds and at least one step per bit.")
    f_need = np.maximum(f_need, 1.0)
    steps = 1 if power_of_two else steps_per_bit
    if power_of_two:
        f_need = 2.0 ** np.ceil(np.log2(f_need) - 1e-9)
    count = int(np.ceil(steps * np.log2(f_need.max()) - 1e-9)) + 1
    return np.minimum(2.0 ** (np.arange(count)[:, None] / steps), f_need[None, :])


class _TrimmedMean:
    """Mean over the samples of arrays (samples, ...) received in chunks, without the `trim` largest values."""

    def __init__(self, trim: int):
        self.trim, self.total, self.count, self.top = trim, None, 0, None

    def add(self, values: np.ndarray):
        total = values.sum(axis=0)
        self.total = total if self.total is None else self.total + total
        self.count += values.shape[0]
        if self.trim:
            pool = values if self.top is None else np.concatenate([self.top, values])
            if pool.shape[0] > self.trim:
                pool = np.partition(pool, pool.shape[0] - self.trim, axis=0)[-self.trim:]
            self.top = pool

    def mean(self) -> np.ndarray:
        if not self.count:
            raise ValueError("Scale selection received no calibration inputs.")
        if not self.trim or self.top is None or self.count <= self.trim:
            return self.total / max(self.count, 1)
        return (self.total - self.top.sum(axis=0)) / (self.count - self.trim)


def _chunks(inputs, chunk_size):
    """Regroup the batches of `inputs` into arrays of `chunk_size()` samples (the last one may be smaller)."""
    buffer, filled = [], 0
    for x in inputs:
        x = np.asarray(x, dtype=np.float64)
        start = 0
        while start < x.shape[0]:
            take = min(chunk_size() - filled, x.shape[0] - start)
            buffer.append(x[start:start + take])
            filled += take
            start += take
            if filled >= chunk_size():
                yield buffer[0] if len(buffer) == 1 else np.concatenate(buffer)
                buffer, filled = [], 0
    if buffer:
        yield np.concatenate(buffer)


class WideningSearch:
    """Streaming exact search over a finite scale grid; `add` does not run the complete network."""

    def __init__(self, node, weights, axis, s_w, s_a, bias, beta, qmax, f_need, bits, power_of_two,
                 per_tensor=False, n_samples=1, outlier_fraction=OUTLIER_FRACTION, steps_per_bit=STEPS_PER_BIT,
                 row_clamp=None, activation_range=None, qmin=None, bias_scale=None, float_reference=False):
        self.node, self.channels, self.s_a = node, np.size(s_w), float(s_a)
        self.float_reference, self.score = float_reference, None
        self.per_tensor, self.bits, self.activation_range = per_tensor, bits, activation_range
        self.n_samples, self.chunk_size = n_samples, 1
        s_w = np.asarray(s_w, dtype=np.float64).reshape(-1)
        f_need = np.broadcast_to(np.asarray(f_need, dtype=np.float64), s_w.shape).copy()
        if (n_samples < 1 or not 0 <= outlier_fraction < 0.5 or not np.isfinite(s_w).all()
                or (s_w <= 0).any() or not np.isfinite(s_a) or s_a <= 0):
            raise ValueError("Scale selection requires positive finite scales, samples, and a valid trim fraction.")
        if not is_supported(node) or not np.isfinite(weights).all():
            raise ValueError("Scale selection requires a supported layer with finite constant weights.")
        if per_tensor:
            f_need[:] = f_need.max()
        # A float reference compares input scales, so every output channel has to contribute to the score.
        self.sel = (np.arange(self.channels) if per_tensor or row_clamp is not None or float_reference
                    else np.flatnonzero(f_need > 1))
        self.in_sel, groups = None, _attributes(node).get("group", 1) if node.op_type == "Conv" else 1
        if groups > 1:
            per_group_out, per_group_in = self.channels // groups, weights.shape[1]
            kept = np.unique(self.sel // per_group_out)
            self.sel = (kept[:, None] * per_group_out + np.arange(per_group_out)).reshape(-1)
            self.in_sel = (kept[:, None] * per_group_in + np.arange(per_group_in)).reshape(-1)
            groups = kept.size
        self.groups, self.row_clamp = groups, row_clamp
        n_sel = self.sel.size
        self.factors = candidate_factors(f_need[self.sel], power_of_two, steps_per_bit)
        scales = (s_w[self.sel] * self.factors).astype(np.float32).astype(np.float64)
        self.factors = scales / s_w[self.sel]
        # A common-factor candidate needs every row, even if one stored scale repeats its predecessor.
        distinct = (np.ones(scales.shape, dtype=bool) if per_tensor else
                    np.concatenate([np.ones((1, n_sel), dtype=bool), np.diff(scales, axis=0) != 0]))
        self.candidate, self.owner = np.nonzero(distinct)
        self.pair_factors = self.factors[self.candidate, self.owner]
        pair_scales = scales[self.candidate, self.owner]
        rows = np.moveaxis(np.take(weights.astype(np.float64), self.sel, axis=axis), axis, 0)
        row_shape = rows.shape[1:]
        rows = rows.reshape(n_sel, -1)
        q_rows = np.clip(np.rint(rows[self.owner] / pair_scales[:, None]), -qmax if qmin is None else qmin, qmax)
        self.out_scale = s_a * pair_scales
        self.bias = np.broadcast_to(0.0 if bias is None else np.asarray(bias).reshape(-1), s_w.shape)[self.sel]
        base_bias_scale = (s_a * s_w * beta if bias_scale is None else np.broadcast_to(bias_scale, s_w.shape))
        stored_bias_scale = (base_bias_scale[self.sel][self.owner] * self.pair_factors).astype(np.float32).astype(np.float64)
        if (not np.isfinite(stored_bias_scale).all() or (stored_bias_scale <= 0).any()
                or not np.isfinite(self.bias).all()):
            raise ValueError("Scale selection produced invalid bias scales or received a nonfinite bias.")
        self.bias_value = np.clip(np.rint(self.bias[self.owner] / stored_bias_scale), INT32_MIN, INT32_MAX) * stored_bias_scale

        stacked = np.concatenate([rows, q_rows])
        self.reference_rows, self.quantized_rows = np.arange(n_sel), n_sel + np.arange(len(q_rows))
        if groups > 1:
            row_groups = np.concatenate([np.arange(n_sel), self.owner]) // (n_sel // groups)
            positions = [np.flatnonzero(row_groups == g) for g in range(groups)]
            width = max(len(p) for p in positions)
            packed = np.zeros((groups * width, stacked.shape[1]))
            mapping = np.empty(len(stacked), dtype=np.int64)
            for g, pos in enumerate(positions):
                idx = g * width + np.arange(len(pos))
                packed[idx], mapping[pos] = stacked[pos], idx
            stacked = packed
            self.reference_rows, self.quantized_rows = mapping[self.reference_rows], mapping[self.quantized_rows]
        self.stacked = np.moveaxis(stacked.reshape((-1,) + row_shape), 0, axis)

        if row_clamp is None:
            self.row_bits = None
            self.levels = np.asarray([bits])
            self.pair_limits = None
        else:
            self.row_bits = np.minimum(row_clamp(np.abs(q_rows.sum(axis=1))), bits)
            if per_tensor:
                layer_bits = np.full(self.factors.shape[0], -np.inf)
                np.maximum.at(layer_bits, self.candidate, self.row_bits)
                self.pair_limits = 2.0 ** layer_bits[self.candidate]
                self.levels = np.asarray([bits])
            else:
                self.pair_limits = None
                self.levels = np.unique(self.row_bits)
        trim = min(math.ceil(outlier_fraction * n_samples), (n_samples - 1) // 2)
        self.errors = [_TrimmedMean(trim) for _ in self.levels]
        self.energies = _TrimmedMean(trim)

    def add(self, x):
        x = np.asarray(x, dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("Scale selection received nonfinite calibration activations.")
        xq = np.rint(x / self.s_a)
        if self.activation_range is not None:
            xq = np.clip(xq, *self.activation_range)
        if self.float_reference:
            # The reference sees the input before this scale's rounding, so costs compare across input scales.
            xq = np.concatenate([xq, x / self.s_a])
        if self.in_sel is not None:
            xq = xq[:, self.in_sel]
        out = _forward(self.node, xq, self.stacked, groups=self.groups)
        y_axis = 1 if self.node.op_type == "Conv" else out.ndim - 1
        out = np.moveaxis(out, y_axis, -1).reshape(out.shape[0], -1, out.shape[y_axis])
        if self.float_reference:
            out, exact = out[:x.shape[0]], out[x.shape[0]:]
        else:
            exact = out
        self.chunk_size = max(1, _CHUNK_ELEMENTS // max((8 if self.float_reference else 4) * out[0].size, 1))
        reference = exact[..., self.reference_rows] * self.s_a + self.bias
        raw = out[..., self.quantized_rows]
        for level, errors in zip(self.levels, self.errors):
            limit = self.pair_limits if self.pair_limits is not None else 2.0 ** level
            if math.isinf(level) and self.row_clamp is None:
                acc = raw + self.bias_value / self.out_scale
                outside = (acc < INT32_MIN) | (acc > INT32_MAX)
                acc[outside] = np.remainder(acc[outside] - INT32_MIN, 2.0 ** 32) + INT32_MIN
                reconstructed = acc * self.out_scale
            else:
                reconstructed = np.clip(raw, -limit, limit) * self.out_scale + self.bias_value
            delta = reconstructed - reference[..., self.owner]
            errors.add(np.mean(delta * delta, axis=1))
        self.energies.add(np.mean(reference * reference, axis=1))

    def result(self):
        if self.energies.count != self.n_samples:
            raise ValueError(f"Scale selection expected {self.n_samples} samples, received {self.energies.count}.")
        energy = np.maximum(self.energies.mean()[self.owner], 0.0) + 1e-30
        best_key, best_factors = None, None
        for level, errors in zip(self.levels, self.errors):
            cost = np.maximum(errors.mean(), 0.0) / energy
            matrix = np.full(self.factors.shape, np.inf)
            valid = np.ones(cost.size, dtype=bool)
            if self.row_bits is not None and not self.per_tensor:
                valid = self.row_bits <= level
            matrix[self.candidate[valid], self.owner[valid]] = cost[valid]
            if self.per_tensor:
                idx = int(np.argmin(matrix.sum(axis=1)))
                factors, score = self.factors[idx], matrix[idx].sum()
            else:
                idx = np.argmin(matrix, axis=0)
                chosen_cost = matrix[idx, np.arange(self.sel.size)]
                if not np.isfinite(chosen_cost).all():
                    continue
                if self.row_bits is not None:
                    witness = np.flatnonzero(self.row_bits == level)
                    delta = cost[witness] - chosen_cost[self.owner[witness]]
                    extra_bits = np.log2(self.pair_factors[witness] /
                                         self.factors[idx[self.owner[witness]], self.owner[witness]])
                    pick = witness[np.lexsort((extra_bits, delta))[0]]
                    idx[self.owner[pick]] = self.candidate[pick]
                factors = self.factors[idx, np.arange(self.sel.size)]
                score = matrix[idx, np.arange(self.sel.size)].sum()
            key = (float(score), float(np.log2(factors).sum()))
            if best_key is None or key < best_key:
                best_key, best_factors = key, factors
        if best_factors is None:
            raise ValueError("No feasible scale combination was found.")
        self.score = best_key[0]
        chosen = np.ones(self.channels)
        chosen[self.sel] = best_factors
        return chosen


def choose_widening_factors(node, inputs, weights, axis, s_w, s_a, bias, beta, qmax, f_need, bits,
                            power_of_two: bool, per_tensor: bool = False, n_samples: int | None = None,
                            outlier_fraction: float = OUTLIER_FRACTION, steps_per_bit: int = STEPS_PER_BIT,
                            row_clamp=None, activation_range=None, qmin=None, bias_scale=None) -> np.ndarray:
    """Choose the least-cost factors on the supplied grid, with a stable preference for less widening on ties."""
    if (np.asarray(f_need) <= 1.0).all():
        candidate_factors(f_need, power_of_two, steps_per_bit)
        return np.ones(np.size(s_w))
    if n_samples is None:
        inputs = list(inputs)
        n_samples = sum(np.shape(x)[0] for x in inputs)
    search = WideningSearch(
        node, weights, axis, s_w, s_a, bias, beta, qmax, f_need, bits, power_of_two, per_tensor, n_samples,
        outlier_fraction, steps_per_bit, row_clamp, activation_range, qmin, bias_scale,
    )
    for x in _chunks(inputs, lambda: search.chunk_size):
        search.add(x)
    return search.result()
