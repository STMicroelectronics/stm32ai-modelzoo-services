# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import numpy as np
import tqdm

from common.quantization.tf_quantizer_base import BaseTFLitePTQQuantizer


class TFLitePTQQuantizer(BaseTFLitePTQQuantizer):
    """TensorFlow Lite Post-Training Quantization (PTQ) for arc fault detection."""

    def _fake_data_gen(self, input_shape):
        """Generate calibration data for AFD inputs of any rank."""
        for _ in tqdm.tqdm(range(5)):
            data = np.random.rand(1, *input_shape)
            yield [data.astype(np.float32)]
