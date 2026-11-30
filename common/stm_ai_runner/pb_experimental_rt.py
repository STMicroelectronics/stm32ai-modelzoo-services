###################################################################################
#   Copyright (c) 2020-2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
"""
Experimental Runtime decoder
"""


from .pb_utils import PbRuntimeDecoder
from . import stm32msg_pb2 as stm32msg


class TvmPbRuntimeDecoder(PbRuntimeDecoder):
    """Decoder for generic TVM RT"""

    def __init__(self):
        """Create object."""  # noqa: DAR101,DAR201,DAR401
        super().__init__(stm32msg.AI_RT_TVM, 'TVM')

    def _def_api_name(self):
        """Return default (id=0) API name"""  # noqa: DAR101,DAR201,DAR401
        return 'tvm'


class GlowPbRuntimeDecoder(PbRuntimeDecoder):
    """Decoder for generic GLOW RT"""

    def __init__(self):
        """Create object."""  # noqa: DAR101,DAR201,DAR401
        super().__init__(stm32msg.AI_RT_GLOW, 'GLOW')

    def _def_api_name(self):
        """Return default (id=0) API name"""  # noqa: DAR101,DAR201,DAR401
        return 'glow'
