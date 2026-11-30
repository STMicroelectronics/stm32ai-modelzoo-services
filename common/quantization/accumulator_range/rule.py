# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""
Accumulation range of the Gemm / Conv kernels of the STM32N6 NPU, as measured on the board
(`_internal/sra_accumulator/README.md`, section 3).

The accumulation of an output row of a MAC kernel is limited to +-2^L, with L set for the whole layer by
S = max over the output rows of |sum of the integer weights of the row| (not by the sum of their absolute values),
and to +-2^31 whatever S is:
  - activations on 8 bits:  L = min(31, max(15, 8 + bitlen(S)))
  - activations on 16 bits: L = min(31, 16 + bitlen(S)) for S > 0
  - L = 15 when S = 0.
The largest accumulation a row can reach is x_range * sum|w| (T = sum|w|). The two agree when the weights of the
row have the same sign (S = T): that is what the sign alignment (`sign_alignment.py`) provides, at no cost.
"""

from __future__ import annotations

import numpy as np

CEILING_BITS = 30.0  # keeps a 2x margin under the 2^31 limit of the accumulator
MIN_CLAMP_BITS = 15


def clamp_bits(max_abs_row_sum, act_bits: int) -> int:
    """log2 of the clamp level of a layer whose largest |sum of the integer weights of a row| is `max_abs_row_sum`."""
    s = int(max_abs_row_sum)
    if s == 0:
        return MIN_CLAMP_BITS
    if act_bits <= 8:
        return min(31, max(MIN_CLAMP_BITS, 8 + s.bit_length()))
    return min(31, 16 + s.bit_length())


def row_clamp_bits(abs_row_sums: np.ndarray, act_bits: int) -> np.ndarray:
    """Clamp contributed by each integer row; the kernel uses the maximum over its output rows."""
    sums = np.asarray(abs_row_sums, dtype=np.float64)
    levels = (8 if act_bits <= 8 else 16) + np.floor(np.log2(np.maximum(sums, 1))) + 1
    return np.where(sums == 0, MIN_CLAMP_BITS, np.clip(levels, MIN_CLAMP_BITS, 31))


def row_sums(int_rows: np.ndarray) -> tuple[int, int]:
    """(S, T) of integer weights `[R, ...]`: max_r |sum of row r| and max_r sum of |row r|."""
    rows = np.asarray(int_rows, dtype=np.int64).reshape(len(int_rows), -1)
    return int(np.abs(rows.sum(axis=1)).max()), int(np.abs(rows).sum(axis=1).max())


def is_exposed(worst_case: float, max_abs_row_sum, act_bits: int) -> bool:
    """True when an accumulation of `worst_case` can go beyond the clamp (or the ceiling) of the layer."""
    return worst_case > 2.0 ** min(clamp_bits(max_abs_row_sum, act_bits), CEILING_BITS)
