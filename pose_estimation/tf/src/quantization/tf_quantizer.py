#  *---------------------------------------------------------------------------------------------*/
#  * Copyright (c) 2022 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from common.quantization.tf_quantizer_base import BaseTFLitePTQQuantizer


class TFLitePTQQuantizer(BaseTFLitePTQQuantizer):
    """TensorFlow Lite Post-Training Quantization (PTQ) for pose estimation."""
    keep_in_float_ops = ['Div'] #or None if no specific operator should be kept in float
    
