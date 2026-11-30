###################################################################################
#   Copyright (c) 2020-2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
"""
Base exceptions definition
"""


_ERROR_INDEX_TOOLS = 500
_ERROR_INDEX_RELOC = 600
_ERROR_INDEX_AIRUNNER = 800


class CustomBaseError(Exception):
    """Base class for exceptions"""
    error = 0
    idx = 0

    def __init__(self, mess=None):
        self.mess = mess
        super(CustomBaseError, self).__init__(mess)

    @property
    def code(self):  # pylint: disable=C0116
        return self.error + self.idx

    def __str__(self):
        _mess = ''
        if self.mess:
            _mess = '{}'.format(self.mess)
        else:
            _mess = '{}'.format(type(self).__doc__.split('\n')[0].strip())
        _msg = 'E{:03d}({}): {}'.format(self.code, type(self).__name__, _mess)
        return _msg


class ToolsError(CustomBaseError):
    """Generic tools error"""
    error = _ERROR_INDEX_TOOLS
    idx = 0


class ParseError(ToolsError):
    """Parsing error"""
    idx = 1


class ParseJsonError(ToolsError):
    """Parsing JSON error"""
    idx = 2


class RelocError(CustomBaseError):
    """Reloc error"""
    error = _ERROR_INDEX_RELOC
    idx = 0


class AiRunnerError(CustomBaseError):
    """AI runner error"""
    error = _ERROR_INDEX_AIRUNNER
    idx = 0
