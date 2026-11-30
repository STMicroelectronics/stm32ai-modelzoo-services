###################################################################################
#   Copyright (c) 2020-2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
"""
Helper functions for STM32 devices
"""

from typing import Optional


from .pb_utils import PbDeviceDecoder
from . import stm32msg_pb2 as stm32msg


STM32_FAMILY_NAME = 'stm32'


_STM32_ID_DEFINITIONS = {  # (see BZ119679)
    0x439: 'STM32F301',
    0x432: 'STM32F37x',
    0x422: 'STM32F30xB/C',
    0x438: 'STM32F30x/F33x',
    0x446: 'STM32F303D/E',

    0x419: 'STM32F4x7',
    0x434: 'STM32F469',
    0x423: 'STM32F401xB/C',
    0x431: 'STM32F411xC/E',
    0x441: 'STM32F412',
    0x421: 'STM32F446',
    0x413: 'STM32F4x',
    0x458: 'STM32F410',
    0x463: 'STM32F413',
    0x433: 'STM32F401xD/E',

    0x435: 'STM32L43xxx',
    0x461: 'STM32L49xxx',
    0x462: 'STM32L45xxx',
    0x464: 'STM32L4x2',
    0x415: 'STM32L4x6xx',
    0x470: 'STM32L4R/S',
    0x471: 'STM32L4Q',

    0x472: "STM32L5[5,6]2xx",

    0x451: "STM32F76x/F77x",
    0x449: 'STM32F746',
    0x452: 'STM32F72x/F73x',

    0x483: 'STM32H7[2,3]x',
    0x450: 'STM32H743/53/50xx and STM32H745/55/47/57xx',
    0x480: 'STM32H7A/7B',
    0x485: 'STM32H7[R,]Sxx',

    0x484: 'STM32H5x',
    0x474: 'STM32H503',

    0x44E: 'STM32C55xx/C56xx',  # see RM0522 - DBGMCU_IDCODE register description
    0x44F: 'STM32C53xx/C54xx',
    0x45A: 'STM32C59xx/C5Axx',

    0x460: 'STM32G07x/8x',
    0x467: 'STM32G0B1/C1',
    0x466: 'STM32G031/41',
    0x456: 'STM32G051/61',

    0x469: 'STM32G474',
    0x468: 'STM32G454',
    0x479: 'STM32G491',

    0x444: 'STM32F03x',
    0x445: 'STM32F04x',
    0x440: 'STM32F03x/F05x',
    0x448: 'STM32F07x',
    0x442: 'STM32F091',

    0x457: 'STM32L0x1',
    0x425: 'STM32L0x2',
    0x417: 'STM32L0x3',
    0x447: 'STM32L0x5',

    0x482: 'STM32U575/585',

    0x494: 'STM32WB1',
    0x495: 'STM32WBxx',

    0x497: 'STM32WLx',

    0x500: 'STM32MP1',
    0x503: 'STM32MP21xx',
    0x499: 'STM32V8xx',
    0x42A: 'STM32U3xx',

    0x155: 'Corstone SSE-300 FVP',
}


_STM32_ID_WITH_NPU_DEFINITIONS = {
    0x486: 'STM32N6xx',
    0x47B: 'STM32H7Pxxx',
}


class Stm32PbDeviceDecoder(PbDeviceDecoder):
    """Device decoder for STM32 device"""

    def __init__(self, sys_info_msg: 'stm32msg.SysInfoMsg'):  # type: ignore[name-defined]
        """Create object."""  # noqa: DAR101,DAR201,DAR401
        super().__init__(sys_info_msg)

    @staticmethod
    def is_valid_device_id(dev_id: int) -> bool:
        """Return true if the device ID is in the stm32 family.

        Parameters
        ----------
        dev_id : int
            Device ID.

        Returns
        -------
        bool
            True if the device ID is in the stm32 family.
        """
        return dev_id in _STM32_ID_DEFINITIONS.keys() or dev_id in _STM32_ID_WITH_NPU_DEFINITIONS.keys()

    @staticmethod
    def create(sys_info_msg: 'stm32msg.SysInfoMsg') -> Optional['Stm32PbDeviceDecoder']:  # type: ignore[name-defined]
        """Return a decoder if the device ID is valid for this family.

        Parameters
        ----------
        sys_info_msg : stm32msg.SysInfoMsg
            System information message.

        Returns
        -------
        Optional[Stm32PbDeviceDecoder]
            Decoder for this family, otherwise None.
        """
        if Stm32PbDeviceDecoder.is_valid_device_id(sys_info_msg.devid):
            return Stm32PbDeviceDecoder(sys_info_msg)
        return None

    def dev_id_to_str(self) -> str:
        """Helper function to return a Human readable device ID description"""  # noqa: DAR101,DAR201,DAR401
        desc_ = f'0x{self.dev_id:X} - '
        ids_ = _STM32_ID_DEFINITIONS.copy()
        ids_.update(_STM32_ID_WITH_NPU_DEFINITIONS)
        desc_ += ids_.get(self.dev_id, 'UNKNOWN')
        return desc_

    @property
    def family(self) -> str:
        """Return family description"""
        # noqa: DAR101,DAR201,DAR401
        return STM32_FAMILY_NAME

    @property
    def has_npu(self) -> bool:
        """Return True if the device has an NPU."""
        # noqa: DAR101,DAR201,DAR401
        return self.dev_id in _STM32_ID_WITH_NPU_DEFINITIONS.keys()
