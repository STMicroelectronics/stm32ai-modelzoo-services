###################################################################################
#   Copyright (c) 2020-2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
"""
NeuralART Runtime decoder
"""

from typing import Tuple


from .pb_utils import PbRuntimeDecoder
from . import stm32msg_pb2 as stm32msg


class STNeuralARTPbRuntimeDecoder(PbRuntimeDecoder):
    """Decoder for generic STNeuralART RT"""

    def __init__(self):
        """Create object."""  # noqa: DAR101,DAR201,DAR401
        super().__init__(stm32msg.AI_RT_ATONN, 'ST Neural ART')

    def _def_api_name(self):
        return 'LL_ATON'

    def op_desc(self, layer_type):
        """Return a description of the layer type"""  # noqa: DAR101,DAR201,DAR401
        op_type_id = layer_type & 0x7FFF
        id_ = op_type_id & 0xF
        desc_ = ''  # default name (HW epoch)
        if id_ == 1:  # Extra HW epoch
            sub_id = (op_type_id & 0xFFFF) >> 4
            desc_ += f'epoch (extra HW.{sub_id})'
        elif id_ == 2:  # SW epoch
            desc_ += 'epoch (SW)'
        elif id_ == 3:  # hybrid epoch
            desc_ += 'epoch (HYBRID)'
        elif id_ == 4:  # epoch controller
            desc_ += 'epoch (EC)'
        else:  # default HW
            desc_ += 'epoch'

        return desc_

    def default_name_tensor(self, node_idx, tens_idx):
        return f'aton_tens_n_{node_idx}_{tens_idx}'

    def default_name_node(self, _, m_id):
        num_ = m_id & 0xFFFF
        num_last_ = m_id >> 16
        if num_last_ & 0x8000:
            return f'EpochBlock_{num_} ({0xFFFF - num_last_ + 1})'
        if num_ != num_last_:
            return f'EpochBlock_{num_} -> {num_last_}'
        return f'EpochBlock_{num_}'

    def m_id(self, _):
        return '-'  # '{}.{}'.format(m_id & 0xFFFF, m_id >> 16)

    def get_tag(self, _, idx_tens, m_id):
        return f'E.{m_id & 0xFFFF}.{idx_tens}'

    def _counter_desc(self, counter_type):
        """return default short description of the counter"""  # noqa: DAR101,DAR201,DAR401
        return f'NPU counters {counter_type}'

    def runtime_desc(self, rt_desc: str, rt_ver: Tuple[int]):
        """Return description of runtime lib"""  # noqa: DAR101,DAR201,DAR401
        desc_, build_, ver_ = self._extract_runtime_desc(rt_desc, rt_ver)
        return f'{desc_} (optimized SW lib v{ver_}{build_} {self.compiler_desc})'
