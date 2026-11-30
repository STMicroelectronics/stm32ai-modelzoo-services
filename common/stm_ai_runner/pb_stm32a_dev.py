###################################################################################
#   Copyright (c) 2020-2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
"""
Helper functions for STM32A devices
"""

from typing import Optional


from .pb_utils import PbDeviceDecoder
from . import stm32msg_pb2 as stm32msg


STM32A_FAMILY_NAME = 'stm32a'


_STM32A_ID_DEFINITIONS = {
}


_STM32A_ID_WITH_NPU_DEFINITIONS = {
    0x3198: 'STM32A98',
}


class Stm32aPbDeviceDecoder(PbDeviceDecoder):
    """Device decoder for STM32A device"""

    def __init__(self, sys_info_msg: "stm32msg.SysInfoMsg"):  # type: ignore[name-defined]
        """Create object."""  # noqa: DAR101,DAR201,DAR401
        super().__init__(sys_info_msg)

    @staticmethod
    def is_valid_device_id(dev_id: int) -> bool:
        """Return true if the device ID is in the stm32a family.

        Parameters
        ----------
        dev_id : int
            Device ID.

        Returns
        -------
        bool
            True if the device ID is in the stm32a family.
        """
        return dev_id in _STM32A_ID_DEFINITIONS.keys() or dev_id in _STM32A_ID_WITH_NPU_DEFINITIONS.keys()

    @staticmethod
    def create(sys_info_msg: "stm32msg.SysInfoMsg") -> Optional['Stm32aPbDeviceDecoder']:  # type: ignore[name-defined]
        """Return a decoder if the device ID is valid for this family.

        Parameters
        ----------
        sys_info_msg : stm32msg.SysInfoMsg
            System information message.

        Returns
        -------
        Optional[Stm32aPbDeviceDecoder]
            Decoder for this family, otherwise None.
        """
        if Stm32aPbDeviceDecoder.is_valid_device_id(sys_info_msg.devid):
            return Stm32aPbDeviceDecoder(sys_info_msg)
        return None

    def dev_id_to_str(self) -> str:
        """Helper function to return a Human readable device ID description"""  # noqa: DAR101,DAR201,DAR401
        desc_ = f'0x{self.dev_id:X} - '
        ids_ = _STM32A_ID_DEFINITIONS.copy()
        ids_.update(_STM32A_ID_WITH_NPU_DEFINITIONS)
        desc_ += ids_.get(self.dev_id, 'UNKNOWN')
        return desc_

    @property
    def family(self) -> str:
        """Return family description"""
        # noqa: DAR101,DAR201,DAR401
        return STM32A_FAMILY_NAME

    @property
    def has_npu(self) -> bool:
        """Return True if the device has an NPU."""
        # noqa: DAR101,DAR201,DAR401
        return self.dev_id in _STM32A_ID_WITH_NPU_DEFINITIONS.keys()
