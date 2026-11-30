# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""
Accumulator range of the STM32N6 NPU kernels (Gemm, MatMul with constant weights, Conv).

The accumulation of a layer is limited to 2^L, with L set by |sum of the weights| of the rows and not by the sum
of their absolute values, and to 2^31 (`_internal/sra_accumulator/README.md`). The fix keeps the accumulation of
layer accuracy against saturation and weight rounding, in the following stages:
  - `sign_alignment.py` (`fix_accumulator_range`), on the float model: the signs of the weights are aligned
    through the layer that feeds them, which raises the limit without changing the function nor the weight
    resolution;
  - `scale_widening.py` (`correct_quantized_model`), on Quark's QDQ model before AdaQuant (installed by
    `quark_patches` around Quark's post-quantization algorithms), so AdaQuant learns on the corrected grid;
  - `scale_widening.py` (`optimize_accumulator_range`), on the saved QDQ model after AdaQuant: the same correction,
    for the residual risks. Each run does analytical integer alignment, then scale selection for the measured
    risks. Both sign passes use no calibration data,
    skip unproven transformations and keep an alignment only if a small output check on fixed-seed synthetic
    inputs confirms it. Widening accounts for the row-sum clamp as well as the 2^30 ceiling and may keep a
    scale when saturation costs less than coarser weights. Bias is added after the MAC clamp. Activation scales
    are widened jointly with the weight scales of the layers they feed (`activation_widening.py`): with 16-bit
    activations, a weight widening lowers the clamp as much as the accumulation. All affected layers
    share calibration inference, and the search minimizes robust local error over its finite scale grid, not
    end-to-end network error or arbitrary unseen inputs.

`rule.py` holds the measured rule. The complete lifecycle is run by common `external_quantization`.
`onnx_extra_options: {AccumulatorRange: false}` switches it off; the default is true for TSR and false for other
use cases. Calls and configuration outside this folder are delimited by "BEGIN / END ACCUMULATOR RANGE" comments.
The int32 bias-range correction (`quark_patches.py`, `scale_selection.py`) is independent of this folder.
"""

from .rule import CEILING_BITS, clamp_bits, is_exposed, row_sums
from .scale_widening import (
    limit_accumulator_range, optimize_accumulator_range, correct_quantized_model, AccumulatorRangeResult,
    CalibrationProbe, install_pre_algorithm_correction, measure_channel_peaks, accumulator_calibration_samples,
)
from .sign_alignment import fix_accumulator_range, align_quantized_signs
