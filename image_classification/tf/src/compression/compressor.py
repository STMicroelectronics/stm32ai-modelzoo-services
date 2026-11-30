# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.compression.compressor import AutoDNNCompressor


class ICCompressor(AutoDNNCompressor):
    """
    AutoDNN compressor for image classification models.
    """
    use_case = 'image_classification'