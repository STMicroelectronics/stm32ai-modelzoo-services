###################################################################################
#   Copyright (c) 2020-2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
"""
ProtoBuff driver helper functions
"""

from binascii import hexlify
from typing import Dict, List, Tuple, Optional
from copy import deepcopy


from . import stm32msg_pb2 as stm32msg

# mypy: disable-error-code=attr-defined
# mypy: disable-error-code=name-defined

# todo - push the STM32 flags/definition in an interface file (TBD) to share them
#        with the C-code.

#  format(32b)    31..24: STM32 series
#                 23..17: spare
#                 16:     FPU is enabled or not
#                 15..12: spare
#                 11:     H7/F7:D$ is enabled
#                 10:     H7/F7:I$ is enabled             F4/L4: ART DCen
#                 9:      F7: ART enabled                 F4/L4: ART ICen   L5: ICACHE
#                 8:      F4/L4/F7:ART Prefetch enabled
#                 7..0:   ART number of cycles (latency)
#


_STM32_SERIES_F4 = 1
_STM32_SERIES_F7 = 2
_STM32_SERIES_H7 = 3
_STM32_SERIES_L5 = 4  # Used for U5/H5 and C5 series
_STM32_SERIES_L4 = 1
_STM32_SERIES_N6 = 5
_STELLAR_SERIES_E = 3
_STELLAR_SERIES_PG = 6


def _is_series(fmt, series):
    return (fmt >> 24) == series


def _decode_sys_config(cache: int) -> List[str]:
    """Return human desc fpu/cache config  # noqa: DAR101,DAR201,DAR401
        see FW c-file aiTestUtility.c
    """

    def _fpu(cache_):
        if cache_ & (1 << 16):
            return ['fpu']
        return ['no_fpu']

    def _lat(cache_):
        if (cache_ >> 24) > 0 and not _is_series(cache, _STM32_SERIES_L5) and not _is_series(cache, _STM32_SERIES_N6):
            return ['art_lat={}'.format(cache_ & 0xFF)]
        return []

    def _art_f4(cache_):
        attr = []
        if cache_ & 1 << 8:
            attr.append('art_prefetch')
        if cache_ & 1 << 9:
            attr.append('art_icache')
        if cache_ & 1 << 10:
            attr.append('art_dcache')
        return attr

    def _icache_l5(cache_):
        return ['icache'] if cache_ & 1 << 9 else []

    def _core_f7h7(cache_):
        attr = []
        if cache_ & 1 << 10:
            attr.append('core_icache')
        if cache_ & 1 << 11:
            attr.append('core_dcache')
        return attr

    def _art_f7(cache_):
        attr = []
        if cache_ & 1 << 8:
            attr.append('art_prefetch')
        if cache_ & 1 << 9:
            attr.append('art_en')
        return attr

    def _extra_n6(cache_):
        attr = []
        if cache_ & 0x1:
            attr.append('npu_cache')
        return attr

    desc = _fpu(cache)
    desc.extend(_lat(cache))

    if _is_series(cache, _STM32_SERIES_F4) or _is_series(cache, _STM32_SERIES_L4):
        attr = _art_f4(cache)
        desc.extend(attr)

    if _is_series(cache, _STM32_SERIES_F7) or _is_series(cache, _STM32_SERIES_H7)\
            or _is_series(cache, _STM32_SERIES_N6) or _is_series(cache, _STELLAR_SERIES_E)\
            or _is_series(cache, _STELLAR_SERIES_PG):
        attr = _core_f7h7(cache)
        desc.extend(attr)

    if _is_series(cache, _STM32_SERIES_F7):
        attr = _art_f7(cache)
        desc.extend(attr)

    if _is_series(cache, _STM32_SERIES_L5):
        attr = _icache_l5(cache)
        desc.extend(attr)

    if _is_series(cache, _STM32_SERIES_N6):
        attr = _extra_n6(cache)
        if attr:
            desc.extend(attr)

    return desc


def bsdchecksum(data):
    """Computing BSD 16b checksum"""  # noqa: DAR101,DAR201,DAR401
    # see https://en.wikipedia.org/wiki/BSD_checksum
    if not isinstance(data, (bytes, bytearray)):
        msg = 'bsdchecksum() - Invalid data type: {} instead \'bytes,bytearray\''.format(type(data))
        raise TypeError(msg)
    checksum = 0
    for char in data:
        checksum = (checksum >> 1) + ((checksum & 1) << 15)
        checksum += char
        checksum &= 0xffff
    return checksum


def _decode_ihex_record(line, count):
    """Decode Intel HEX record format"""  # noqa: DAR101,DAR201,DAR401
    dec = {}
    line = line.rstrip('\r\n')
    if line[0] == ':':
        # Record format - Intel Hex format: ":llaaaatt[dd...]cc"
        #
        #   ll    number of data (dd)
        #   aaaa  offset
        #   tt    type
        #       00 - data record
        #       01 - end-of-file record
        #       02 - extended segment address record
        #       04 - extended linear address record     @ = dd << 16 | aa
        #       05 - start linear address record
        #   dd    data
        #   cc    checksum
        #
        bin_ = bytearray.fromhex(line[1:])
        ll_, aaaa_, tt_ = bin_[0], bin_[1:3], bin_[3:4]
        dd_ = bin_[4:4 + ll_]
        # cc = bin[-1]
        if tt_ == b'\x05':  # Start linear address
            dec['start_addr'] = int(hexlify(dd_), 16) << 16 + int(hexlify(aaaa_), 16)
        elif tt_ == b'\x04':  # Extended Linear Address Records (HEX386)
            dec['addr'] = int(hexlify(dd_), 16) << 16 + int(hexlify(aaaa_), 16)
        elif tt_ == b'\x02':  # Extended Segment Address Records (HEX86)
            dec['addr'] = int(hexlify(dd_), 16) << 4 + int(hexlify(aaaa_), 16)
        elif tt_ == b'\x00':  # data record
            # dec['data'] = dd_[::-1]
            dec['data'] = dd_
            dec['offset'] = int(hexlify(aaaa_), 16)
        elif tt_ == b'\x01':
            dec['eof'] = True
        else:
            msg_ = 'Invalid Intel HEX record type - line={}'.format(count)
            raise ValueError(msg_)
    return dec


def dump_ihex_file(filepath, fill_with_zeros=True):
    """Decode Intel HEX file"""  # noqa: DAR101,DAR201,DAR401
    segments = []
    count = 0
    # fill_with_zeros = True
    with open(filepath) as file_:
        for line in file_:
            count += 1
            line = line.strip()
            if line[0] != ':':
                msg_ = 'Invalid Intel HEX file - {}:{}'.format(count, filepath)
                raise ValueError(msg_)
            dec = _decode_ihex_record(line, count)
            if 'addr' in dec:
                segment = {
                    'addr': dec['addr'],
                    'data': bytearray()
                }
                lba = segment['addr']  # LBA
                next_off = 0
                segments.append(segment)
            elif 'data' in dec:
                if next_off != dec['offset']:
                    if fill_with_zeros:
                        segments[-1]['data'] += bytearray(dec['offset'] - len(segments[-1]['data']))
                    else:
                        segment = {
                            'addr': lba + dec['offset'],
                            'data': bytearray()
                        }
                        segments.append(segment)
                segments[-1]['data'] += dec['data']
                next_off = dec['offset'] + len(dec['data'])
        file_.close()
    return segments


def to_version(ver):
    """Convert uint32 version to tuple (major, minor, sub)"""  # noqa: DAR101,DAR201,DAR401
    return (ver >> 24 & 0xFF, ver >> 16 & 0xFF, ver >> 8 & 0xFF)


_SUPPORTED_AI_ARM_TOOLS = {
    stm32msg.AI_GCC: 'GCC',
    stm32msg.AI_IAR: 'IAR',
    stm32msg.AI_MDK_5: 'AC5',
    stm32msg.AI_MDK_6: 'AC6',
    stm32msg.AI_HTC: 'HTC',
    stm32msg.AI_GHS: 'GHS',
}


def _tools_desc(tools_id: int) -> str:
    """Return short description of the associated tools"""  # noqa: DAR101,DAR201,DAR401
    return _SUPPORTED_AI_ARM_TOOLS.get(tools_id, 'UNKNOWN')


class PbRuntimeDecoder():
    """Default decoder for generic AI RT"""
    def __init__(self, rt_id: int = 0, name: str = 'undefined'):
        self._rt_id: int = rt_id
        self._name: str = name
        self._config = {}

    def set_rt_id(self, rt_id: int):
        """set the full runtime id"""  # noqa: DAR101,DAR201,DAR401
        self._rt_id = rt_id

    @property
    def compiler_id(self):
        """Return compiler ID"""
        # noqa: DAR101,DAR201,DAR401
        return self._rt_id >> stm32msg.AI_TOOLS_POS & 0xFF

    @property
    def compiler_desc(self):
        """Return compiler description"""
        # noqa: DAR101,DAR201,DAR401
        return _tools_desc(self.compiler_id)

    @property
    def extra(self):
        """Return extra info"""
        # noqa: DAR101,DAR201,DAR401
        return self._rt_id >> 24 & 0xFF

    def _def_api_name(self):
        """Return default (id=0) API name"""  # noqa: DAR101,DAR201,DAR401
        return ''

    @property
    def api_id(self):
        """Return api ID"""
        # noqa: DAR101,DAR201,DAR401
        return self._rt_id >> stm32msg.AI_RT_API_POS & 0xFF

    @property
    def api_desc(self):
        """Return api desc"""
        # noqa: DAR101,DAR201,DAR401
        msg_ = self._def_api_name()
        if self.api_id & stm32msg.AI_RT_API_ST_AI:
            msg_ = 'st-ai'
        if self.api_id & stm32msg.AI_RT_API_RELOC:
            msg_ += '+reloc'
        if self.api_id & stm32msg.AI_RT_API_LITE:
            msg_ = '+lite'
        return msg_

    @property
    def name(self):
        """return name fo the RT decoder"""
        # noqa: DAR101,DAR201,DAR401
        return f'{self._name} ({self.api_desc} api)'

    def has_params(self):
        """Indicates if the size of the params is provided"""  # noqa: DAR101,DAR201,DAR401
        return self.extra & 2 == 0

    def has_activations(self):
        """Indicates if the size of the activations is provided"""  # noqa: DAR101,DAR201,DAR401
        return self.extra & 1 == 0

    def has_macc(self):
        """Indicates if the macc is provided"""  # noqa: DAR101,DAR201,DAR401
        return self.extra & 4 == 0

    def op_desc(self, _):
        """return desc of the operator"""  # noqa: DAR101,DAR201,DAR401
        return "undefined"

    def op_type(self, op_type):
        """return type of the operator"""  # noqa: DAR101,DAR201,DAR401
        return op_type & 0x7FFF

    def m_id(self, _):
        """return index of the operator"""  # noqa: DAR101,DAR201,DAR401
        return -1

    def get_tag(self, idx_node, idx_tens, _):
        """return associated tag of the operator"""  # noqa: DAR101,DAR201,DAR401
        return f'N.{idx_node}.{idx_tens}'

    def default_name_tensor(self, node_idx, tens_idx):
        """return default name of the tensor"""  # noqa: DAR101,DAR201,DAR401
        return f'ai_tens_n_{node_idx}_{tens_idx}'

    def default_name_node(self, node_idx, _):
        """return name of the operator"""  # noqa: DAR101,DAR201,DAR401
        return f'ai_node_{node_idx}'

    def counter_decode(self, counter_type, counters):
        """return perf counters"""  # noqa: DAR101,DAR201,DAR401
        cts = []
        type_ = counter_type >> stm32msg.COUNTER_FMT_POS & stm32msg.COUNTER_FMT_MASK
        if type_ == stm32msg.COUNTER_FMT_64B:
            for idx in range(len(counters) // 2):
                c_v = counters[idx * 2] | counters[idx * 2 + 1] << 32
                cts.append(c_v)
        elif type_ == stm32msg.COUNTER_FMT_32B:
            for c_v in counters:
                cts.append(c_v)
        return cts

    def _counter_desc(self, _):
        """return default short description of the counter"""  # noqa: DAR101,DAR201,DAR401
        return "counter"

    def counter_desc(self, counter_type):
        """return short description of the counter"""  # noqa: DAR101,DAR201,DAR401
        type_ = counter_type & stm32msg.COUNTER_TYPE_MASK
        if type_ == stm32msg.COUNTER_TYPE_CPU:
            return "CPU cycles"
        return self._counter_desc(counter_type)

    def _extract_runtime_desc(self, rt_desc: str, rt_ver: Tuple[int]):
        """Return tuple with extracted desc_, build and version"""  # noqa: DAR101,DAR201,DAR401
        rt_ver_ = '.'.join([str(v_) for v_ in to_version(rt_ver)])
        desc_ = rt_desc.split()
        rt_build_ = ''
        rt_desc_ = rt_desc
        if desc_ and desc_[-1]:
            try:
                rt_build_ = '-' + hex(int(desc_[-1], 16)).lower()
                rt_build_ = rt_build_.replace('0x', '')
                rt_desc_ = ' '.join(desc_[:-1])
            except ValueError:
                rt_build_ = ''
        return rt_desc_, rt_build_, rt_ver_

    def runtime_desc(self, rt_desc: str, rt_ver: Tuple[int]):
        """Return description of runtime lib"""  # noqa: DAR101,DAR201,DAR401
        desc_, build_, ver_ = self._extract_runtime_desc(rt_desc, rt_ver)
        return f'v{ver_}{build_} compiled with {desc_} ({self.compiler_desc})'

    def build_option_parameter(self, user_options: int = 0, sample_idx: int = -1):
        """Build the 'option' parameter (run command, default)"""  # noqa: DAR101,DAR201,DAR401
        param_option = 1 if (sample_idx >= 0 and sample_idx == 0) else 0
        param_option |= (user_options << 8)
        return param_option

    def to_dict(self) -> Dict[str, str]:
        """Return a dict with the runtime decoder info"""  # noqa: DAR101,DAR201,DAR401
        return {
            'name': self.name,
            'rt_id': f'0x{self._rt_id:x}',
            'compiler': self.compiler_desc,
            'api': self.api_desc,
            'has_params': str(self.has_params()),
            'has_activations': str(self.has_activations()),
            'has_macc': str(self.has_macc()),
        }

    def __str__(self) -> str:
        """."""  # noqa: DAR101,DAR201,DAR401
        desc_ = f'RT_DECODER: {self.name}, id=0x{self._rt_id:x}, compiler={self.compiler_desc}'
        desc_ += f', act={self.has_activations()}, params={self.has_params()}, macc={self.has_macc()}'
        return desc_


class PbDeviceDecoder():
    """Default decoder for generic device"""

    def __init__(self, sys_info_msg: 'stm32msg.SysInfoMsg'):
        """Create object."""  # noqa: DAR101,DAR201,DAR401
        self._sys_info_msg: stm32msg.SysInfoMsg = deepcopy(sys_info_msg)
        self._config: Dict[str, str] = {}
        self._s_msgs: List[str] = []

    @property
    def family(self) -> str:
        """Return family description"""
        # noqa: DAR101,DAR201,DAR401
        return "UNKNOWN"

    @property
    def arch_family(self) -> str:
        """Return a short description of arch family"""
        # noqa: DAR101,DAR201,DAR401
        return "ARM Cortex(r) MCU"

    @property
    def dev_id(self) -> int:
        """Return device ID value"""
        # noqa: DAR101,DAR201,DAR401
        return self._sys_info_msg.devid

    def dev_id_to_str(self) -> str:
        """Helper function to return a Human readable device ID description"""  # noqa: DAR101,DAR201,DAR401
        return f'0x{self.dev_id:X} - UNKNOWN'

    @property
    def sys_clk(self) -> int:
        """Return sys/mcu clock value (Hertz)"""
        # noqa: DAR101,DAR201,DAR401
        return self._sys_info_msg.sclock

    @property
    def bus_clk(self) -> int:
        """Return main bus clock value (Hertz)"""
        # noqa: DAR101,DAR201,DAR401
        return self._sys_info_msg.hclock

    @property
    def has_npu(self) -> bool:
        """Return True if the device has an NPU."""
        # noqa: DAR101,DAR201,DAR401
        return False

    def attrs(self) -> List[str]:
        """Return the device settings"""  # noqa: DAR101,DAR201,DAR401
        attrs_ = _decode_sys_config(self._sys_info_msg.cache)
        extended_attrs_ = self._decode_config_attrs()
        # device attrs from config/s_msg are used in priority
        if extended_attrs_ is not None:
            attrs_.extend(extended_attrs_)
        else:
            attrs_.extend(self._decode_extra_attrs())
        return attrs_

    def _decode_config_attrs(self) -> Optional[List[str]]:
        """Decode the device config from the 's:' messages"""  # noqa: DAR101,DAR201,DAR401
        if not self._config or not self.has_npu:
            return None
        attrs_ = []
        npu_cache = int(self._config.get('npu_cache', '0'))
        attrs_.append(f'npu_cache={npu_cache}')
        for key, val in self._config.items():
            if 'freq' in key:
                attrs_.append(f'{key}={int(int(val) / 1000000)}MHz')
        return attrs_

    def _decode_extra_attrs(self) -> List[str]:
        """Decode extra attributes from the sys_info_msg.extra field"""  # noqa: DAR101,DAR201,DAR401
        attrs_ = []
        if not hasattr(self._sys_info_msg, 'extra'):
            return attrs_
        if self.has_npu:
            if len(self._sys_info_msg.extra) > 3:
                attrs_.append(f'npu_freq={int(self._sys_info_msg.extra[1] / 1000000)}MHz')
                attrs_.append(f'nic_freq={int(self._sys_info_msg.extra[2] / 1000000)}MHz')
        return attrs_

    def get_desc(self) -> str:
        """Return short description of the device settings"""  # noqa: DAR101,DAR201,DAR401
        desc_ = self.family + ' family - '
        desc_ += self.dev_id_to_str()
        desc_ += f' @{self.sys_clk / 1000000:.0f}/'
        desc_ += f'{self.bus_clk / 1000000:.0f}MHz'
        return desc_

    def update(self, s_msgs: List[str]):
        """Save the config info from the 's:' message"""  # noqa: DAR101,DAR201,DAR401
        # filter the s-msgs with 'config' category
        self._s_msgs = [msg_.replace('s:config:', '') for msg_ in s_msgs if msg_.startswith('s:config:')]
        self._s_msgs.append(f'dev_family:{self.family}')
        self._s_msgs.append(f'dev_desc:{self.dev_id_to_str()}')
        for s_msg_ in s_msgs:
            tokens_ = s_msg_.split(':')
            if len(tokens_) > 3 and tokens_[0] == 's' and tokens_[1] == 'config':
                self._config[tokens_[2]] = ':'.join(tokens_[3:])

    def extras(self) -> List[str]:
        """Return device config ('s:' message format)"""  # noqa: DAR101,DAR201,DAR401
        return self._s_msgs

    def to_dict(self) -> Dict[str, str]:
        """Return device config as a dict"""  # noqa: DAR101,DAR201,DAR401
        return {
            'family': self.family,
            'dev_id': f'0x{self.dev_id:X}',
            'dev_desc': self.dev_id_to_str(),
            'sys_clk': f'{self.sys_clk / 1000000:.0f}MHz',
            'bus_clk': f'{self.bus_clk / 1000000:.0f}MHz',
            'has_npu': str(self.has_npu),
            'attrs': ','.join(self.attrs()),
            'config': ','.join(self._s_msgs)
        }

    def __str__(self) -> str:
        """."""  # noqa: DAR101,DAR201,DAR401
        desc_ = f'DEV_DECODER: {self.get_desc()}, {self.attrs()}, {self._s_msgs}'
        return desc_
