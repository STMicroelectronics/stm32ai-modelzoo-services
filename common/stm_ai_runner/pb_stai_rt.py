###################################################################################
#   Copyright (c) 2020-2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
"""
STAI Runtime decoder
"""


from .stm_ai_utils import stm_ai_node_type_to_str
from .stm_ai_utils import RT_ST_AI_NAME
from .pb_utils import PbRuntimeDecoder
from . import stm32msg_pb2 as stm32msg


class StaiPbRuntimeDecoder(PbRuntimeDecoder):
    """Decoder for generic/legacy STM.AI RT"""

    def __init__(self, rt_id: int = stm32msg.AI_RT_STM_AI, name: str = RT_ST_AI_NAME):  # type: ignore[attr-defined]
        """Create object."""  # noqa: DAR101,DAR201,DAR401
        super().__init__(rt_id, name)

    def _def_api_name(self):
        """Return default (id=0) API name"""  # noqa: DAR101,DAR201,DAR401
        return 'legacy'

    def op_desc(self, layer_type):
        return stm_ai_node_type_to_str(layer_type & 0x7FFF)

    def m_id(self, m_id):
        return m_id


class RelocStaiPbRuntimeDecoder(PbRuntimeDecoder):
    """Decoder for reloc STM.AI RT (deprecated)"""

    def __init__(self, rt_id: int = stm32msg.AI_RT_STM_AI_RELOC,  # type: ignore[attr-defined]
                 name: str = RT_ST_AI_NAME + '/RELOC'):
        """Create object."""  # noqa: DAR101,DAR201,DAR401
        super().__init__(rt_id, name)
