# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.registries.compressor_registry import COMPRESSOR_WRAPPER_REGISTRY

from image_classification.tf.src.compression import ICCompressor

__all__ = ['ICCompressor']

# Register the compressor class
COMPRESSOR_WRAPPER_REGISTRY.register(
    compressor_name="autodnn_compressor",
    framework="tf",
    use_case="image_classification"
)(ICCompressor)