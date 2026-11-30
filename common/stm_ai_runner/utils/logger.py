###################################################################################
#   Copyright (c) 2020-2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
"""
Logging facilities

Version: 2.0

# Description

The `get_logger(..)` function is a utility function that creates and configures a logger object.
It allows you to specify the logger's name, logging level, color output, log file name,
and other configurations. The logger can be used to log messages at different levels
(DEBUG, INFO, WARNING, ERROR, CRITICAL) and can output to both the console and a log file.

- when filename is provided, the logger will write all messages to the specified file
  in addition to the console (sys.stdout by default).
- the logger supports colorized output for console messages, making it easier to distinguish
  between different log levels. The `colorama` library is used for color support, and it will be
  automatically initialized if available.
- `get_logger_level()/set_logger_level()` functions are provided to get and set the logging level
  of the logger object. Only the console handler's level will be updated when using `set_logger_level()`.
- sys.stdout is used as the default stream for console output, but you can specify a different stream
  if needed (e.g., `get_logger(stream=<StringIO object>)`).

```python
   logger = get_logger()
```

Without any parameters, the logger will be created with the default settings, the logger will have
the name 'root', logging level will be logging.WARNING, and will output messages to the console.

# History

- 1.0: Initial version
- 1.1: Added support for colorized output and improved formatting
- 1.2: Added support for TARGET msgs
- 2.0: Added multiple line support and improved indentation handling
       Use LoggerAdapter to manage logger instances

"""

import logging
import os
import sys
import re
from io import StringIO
from pathlib import Path
from typing import Union, Optional, Dict, List
from datetime import datetime


try:
    from colorama import init, Fore, Style, deinit
except ImportError:
    init = Fore = Style = deinit = None


def _escape_ansi(line: str) -> str:
    """Remove ANSI character from string"""  # noqa: DAR101,DAR201
    ansi_escape = re.compile(r'(\x9B|\x1B\[)[0-?]*[ -/]*[@-~]')
    return ansi_escape.sub('', str(line))


def _remove_color_tags(msg: str) -> tuple[str, str]:
    """Remove color tags from message"""  # noqa: DAR101,DAR201

    tags = [':I:', ':E:', ':W:', ':D:', ':C:', ':R:', ':T:']
    tag_found = ''

    for tag in tags:
        if tag in msg:
            tag_found = tag if not tag_found else tag_found
            msg = msg.replace(tag, '')

    return msg, tag_found


def _is_msg_from_target(msg: str) -> bool:
    """Check if the message is from a target."""  # noqa: DAR101,DAR201
    return len(msg) != 0 and msg.strip().startswith('[TARGET:')


class BaseFormatter(logging.Formatter):
    """Base Log Formatter"""

    indent = 0
    inc = 0

    _NO_INDENT_LVLS = ['ERROR', 'CRITICAL']
    _SUPPORTED_CONFIGS = ['console', 'file', 'full']
    _INDENT_IN = '->'
    _INDENT_OUT = '<-'
    _INDENT_SIZE = len(_INDENT_IN) + 1
    _LVL_NAME_SIZE = 4  # Size of the level name prefix (e.g., '[E] ' or 'ERR ')

    def __init__(self, format_str="%(levelname)s%(message)s", configs: Optional[List[str]] = None):
        """Initialize the formatter."""  # noqa: DAR101,DAR201
        if configs is None:
            configs = []
        self._configs: List[str] = [conf.lower() for conf in configs.copy()]
        if 'console' not in self._configs and 'file' not in self._configs:
            self._configs.append('console')
        checked_configs = all([conf in self._SUPPORTED_CONFIGS for conf in self._configs])
        assert checked_configs, f"Invalid config(s): {self._configs}. Supported configs are: {self._SUPPORTED_CONFIGS}"
        assert 'console' in self._configs or 'file' in self._configs, "only 'console' or 'file' config is allowed."
        super(BaseFormatter, self).__init__(fmt=format_str)

    @property
    def is_console(self) -> bool:
        """Check if the formatter is for console output."""
        # noqa: DAR101,DAR201
        return 'console' in self._configs

    @property
    def is_file(self) -> bool:
        """Check if the formatter is for file output."""
        # noqa: DAR101,DAR201
        return 'file' in self._configs

    @property
    def is_full(self) -> bool:
        """Check if the formatter is for full output."""
        # noqa: DAR101,DAR201
        return 'full' in self._configs

    def formatTime(self, record: logging.LogRecord, datefmt: Optional[str] = None) -> str:
        """Format the time for the record."""  # noqa: DAR101,DAR201
        datefmt = "%H:%M:%S"
        s = super(BaseFormatter, self).formatTime(record, datefmt=datefmt)
        s = '%s,%03d' % (s, record.msecs)
        return s

    def auto_indent(self, enable: bool = True):
        """Enable or disable indentation increment."""  # noqa: DAR101,DAR201
        self.inc = self._INDENT_SIZE if enable else 0

    def _lvl_name(self, record: logging.LogRecord) -> str:
        """Get the level name for the record."""  # noqa: DAR101,DAR201
        if self.is_console:
            if record.levelname in ["INFO"] and not self.is_full:
                return ''
            return f'[{record.levelname[0]}] ' if record.levelname else ''
        return f'{record.levelname[:3]} ' if record.levelname else ''

    def _indent(self, record: logging.LogRecord) -> str:
        """Indent the message based on its content."""  # noqa: DAR101,DAR201
        inc_ = 0
        msg_ = _escape_ansi(record.getMessage())
        if msg_.startswith(':R:'):
            self.indent = 0
            # msg_ = msg_[3:]
        if msg_.startswith(self._INDENT_IN):
            inc_ = self.inc
        elif msg_.startswith(self._INDENT_OUT):
            self.indent -= self.inc
            self.indent = 0 if self.indent < 0 else self.indent
        indent_ = ' ' * self.indent if record.levelname not in self._NO_INDENT_LVLS else ''
        lines = msg_.splitlines()
        if len(lines) > 1:
            msg_ = "\n".join(indent_ + line for line in lines)
        else:
            msg_ = indent_ + lines[0] if lines else ''
        self.indent += inc_
        return msg_

    def _format(self, record: logging.LogRecord) -> logging.LogRecord:
        """Update the specified record"""  # noqa: DAR101,DAR201
        return record

    def format(self, record: logging.LogRecord):
        """Format the specified record as text"""  # noqa: DAR101,DAR201

        # Update the record levelname to 'TARGET' if the message is a target message
        record.levelname = 'TARGET' if _is_msg_from_target(str(record.msg)) else record.levelname

        # Prepare the record for specific formatting
        if not hasattr(record, 'is_pre_formatted_'):
            record.msg_ = self._indent(record)  # type: ignore[attr-defined]
            record.msg_, record.extra_ = _remove_color_tags(record.msg_)  # type: ignore[attr-defined]
            record.is_pre_formatted_ = True  # type: ignore[attr-defined]
            record.is_intended_ = self.indent > 0  # type: ignore[attr-defined]

        # Original msg is already expended in _indent() method (i.e. call of record.getMessage())
        record.args = None

        # Add the level name prefix to the message(s)
        lvlname_ = self._lvl_name(record)
        lines = record.msg_.splitlines()  # type: ignore[attr-defined]

        h_size_ = 0
        if len(lines) > 1:
            record.msg = ""
            h_size_ += len(super(BaseFormatter, self).format(record))

        if self.is_console and lvlname_ == '' and record.is_intended_:  # type: ignore[attr-defined]
            if record.msg_.strip().startswith(self._INDENT_IN):  # type: ignore[attr-defined]
                h_size_ += self._INDENT_SIZE
        elif lvlname_:
            h_size_ += self._LVL_NAME_SIZE
            if record.msg_.strip().startswith(self._INDENT_IN):  # type: ignore[attr-defined]
                h_size_ += self._INDENT_SIZE

        final_msgs = [] if len(lines) > 0 else [lvlname_ + record.msg_]  # type: ignore[attr-defined]
        for idx, line in enumerate(lines):
            if idx == 0:
                final_msgs.append(lvlname_ + line)
            else:
                final_msgs.append(' ' * h_size_ + line)

        record.msg = "\n".join(final_msgs)
        record.module = f'{str(record.module):.>16}'
        record.lineno = f'{str(record.lineno):4}'

        # Call the subclass's _format method to update the record
        self._format(record)

        # Call the parent class's format method to handle the actual formatting
        return super(BaseFormatter, self).format(record)


class ColorFormatter(BaseFormatter):
    """Color Formatter"""

    def __init__(self, format_str="%(message)s", configs: Optional[List[str]] = None):
        """Constructor"""  # noqa: DAR101,DAR201
        configs_ = [] if configs is None else configs.copy()
        if 'console' not in configs_:
            configs_.append('console')
        super(ColorFormatter, self).__init__(format_str=format_str, configs=configs_)

    def _get_colors(self) -> Dict[str, str]:
        """Get the color mapping for log levels and tags."""  # noqa: DAR101,DAR201
        COLORS = {
            "WARNING": Fore.YELLOW,
            "ERROR": Fore.RED + Style.BRIGHT,
            "DEBUG": Fore.CYAN,
            # "INFO": Fore.GREEN,  # no-color, default behavior for INFO messages
            "CRITICAL": Fore.RED + Style.BRIGHT,
            "TARGET": Fore.MAGENTA,
        }
        return COLORS

    def _format(self, record: logging.LogRecord) -> logging.LogRecord:
        """Format the specified record as text"""  # noqa: DAR101,DAR201

        color = self._get_colors().get(record.levelname, '')
        reset = Style.RESET_ALL if color else ''

        if color and os.name == 'nt' and os.environ.get('MSYSTEM'):
            deinit()
            init()  # work-around to avoid to lost the color (Windows-git-bash env)

        if record.extra_ and record.levelname in ["INFO"]:  # type: ignore[attr-defined]
            tag_to_c = {f':{item[0][0]}:': item[1] for item in self._get_colors().items()}
            color = tag_to_c.get(record.extra_, '')  # type: ignore[attr-defined]
            reset = Style.RESET_ALL if color else ''

        record.msg = color + record.msg + reset

        return record


class DefaultFormatter(BaseFormatter):
    """Default Formatter"""

    def __init__(self, format_str="%(message)s", configs: Optional[List[str]] = None):
        """Constructor"""  # noqa: DAR101,DAR201
        configs_ = [] if configs is None else configs.copy()
        if 'console' not in configs_:
            configs_.append('console')
        super(DefaultFormatter, self).__init__(format_str=format_str, configs=configs_)

    def _format(self, record: logging.LogRecord) -> logging.LogRecord:
        """Update the specified record"""  # noqa: DAR101,DAR201
        return record


class FileFormatter(BaseFormatter):
    """File Formatter"""

    def __init__(self, format_str="%(asctime)s %(module)16s:%(lineno)4s %(message)s",
                 configs: Optional[List[str]] = None):
        configs_ = [] if configs is None else configs.copy()
        if 'file' not in configs_:
            configs_.append('file')
        super(FileFormatter, self).__init__(format_str=format_str, configs=configs_)

    def _format(self, record: logging.LogRecord) -> logging.LogRecord:
        """Update the specified record"""  # noqa: DAR101,DAR201
        return record


class MultiLineStrHandler(logging.StreamHandler):
    """Multi-line stream handler"""

    def __init__(self, stream: Optional[StringIO] = None):
        """."""  # noqa: DAR101,DAR201
        stream = sys.stdout if stream is None else stream
        super(MultiLineStrHandler, self).__init__(stream)


class MultiLineFileHandler(logging.FileHandler):
    """Multi-line file handler"""

    def __init__(self, filename: str, mode: str = 'w', encoding: Optional[str] = None):
        """."""  # noqa: DAR101,DAR201
        super(MultiLineFileHandler, self).__init__(filename, mode=mode, encoding=encoding)


class StreamFilter(logging.Filter):
    """Allow records with a level greater than or equal to the specified level."""

    def __init__(self, level: int, name: str = ''):
        super().__init__(name=name)
        self.level = level

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= self.level


class CustomLoggerAdapter(logging.LoggerAdapter):
    """Custom Logger adapter."""

    @property
    def level(self):
        """Get the effective level for the underlying logger."""
        # noqa: DAR101,DAR201
        return self.getEffectiveLevel()

    @property
    def handlers(self):
        """Get the handlers of the underlying logger."""
        # noqa: DAR101,DAR201
        return self.logger.handlers

    def removeHandler(self, hdlr):
        """
        Remove the specified handler from the underlying logger.
        """  # noqa: DAR101,DAR201
        self.logger.removeHandler(hdlr)

    def setLevel(self, level):
        """
        Set the specified level on the underlying logger.
        """  # noqa: DAR101,DAR201
        set_logger_level(self.logger, level)

    def getEffectiveLevel(self):
        """
        Get the effective level for the underlying logger.
        """  # noqa: DAR101,DAR201
        return get_logger_level(self.logger)


_MGR_ADAPTERS: Dict[str, CustomLoggerAdapter] = {}


def get_logger(name: Optional[str] = None, level: int = logging.WARNING,
               color: bool = True, filename: Optional[Union[str, Path]] = None,
               **kwargs) -> CustomLoggerAdapter:
    """Create and configure a logger.

    Parameters
    ----------
    name : str or None
        Logger name.
    level : int
        Console log level.
    color : bool
        If True, enables colorized output.
    filename : str or None
        Optional log file path.
    **kwargs
        Optional handler and formatter configuration:

        auto_indent : bool, default=True
            If True, automatically indents messages between ``->`` and ``<-``
            markers, including multiline messages.
        stream : file-like object, default=sys.stdout
            Stream used by the console handler.
        mode : str, default='w'
            File mode used when opening ``filename``.
        configs : str or list[str] or None, default=None
            Formatter configuration. Supported values are ``'console'``,
            ``'file'``, and ``'full'``. A string is treated as a single-item
            list.

    Returns
    -------
    CustomLoggerAdapter
        Configured logger adapter.
    """

    logger = logging.getLogger(name)

    # Avoid duplicate handlers if called multiple times
    logger_adapter = _MGR_ADAPTERS.get(logger.name, None)
    if logger_adapter is not None:
        return logger_adapter

    if init is not None and color:
        init()
    else:
        color = False

    auto_indent: bool = kwargs.get('auto_indent', True)
    stream: StringIO = kwargs.get('stream', sys.stdout)
    mode: str = kwargs.get('mode', 'w')
    configs: Optional[Union[str, List[str]]] = kwargs.get('configs', None)

    logger.setLevel(logging.DEBUG if filename is not None else level)
    logger.propagate = False  # Prevent log messages from being propagated to the root logger

    configs = [configs] if configs is not None and isinstance(configs, str) else configs

    # File handler - write to file - Is called first.
    if filename is not None:
        filename = str(filename) if isinstance(filename, Path) else filename
        fh = MultiLineFileHandler(filename, mode=mode, encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        fh_formatter = FileFormatter(configs=configs)
        fh_formatter.auto_indent(auto_indent)
        fh.setFormatter(fh_formatter)
        logger.addHandler(fh)

    # Console handler - write to console - Is called second (after file handler is available).
    ch = MultiLineStrHandler(stream=stream)
    ch.setLevel(level)
    ch_formatter = ColorFormatter(configs=configs) if color else DefaultFormatter(configs=configs)
    ch_formatter.auto_indent(auto_indent)
    ch.setFormatter(ch_formatter)
    ch.addFilter(StreamFilter(name=logger.name, level=level))
    logger.addHandler(ch)

    _MGR_ADAPTERS[logger.name] = CustomLoggerAdapter(logger, {})
    created_date = datetime.now().strftime("%d/%m/%Y-%H:%M:%S")  # ctime()
    _MGR_ADAPTERS[logger.name].debug(f"Creating logger, date={created_date} logger={_MGR_ADAPTERS[logger.name]}"
                                     f" filename='{filename}'")

    return _MGR_ADAPTERS[logger.name]


def get_logger_level(name: Optional[Union[logging.Logger, CustomLoggerAdapter, str]] = None) -> int:
    """Get the effective console level of a logger.

    Parameters
    ----------
    name : logging.Logger or CustomLoggerAdapter or str
        Logger object, logger adapter, or logger name. ``None`` selects the root logger.

    Returns
    -------
    int
        The console handler level when the logger was created by
        :func:`get_logger`; otherwise, the logger level. Returns
        ``logging.NOTSET`` when no logger level is configured.
    """
    if isinstance(name, (CustomLoggerAdapter, logging.Logger)):
        logger = name
    else:
        logger = logging.getLogger(name)
    n_handlers = len(logger.handlers) if logger.handlers else 0
    if n_handlers and n_handlers <= 2 and isinstance(logger.handlers[-1], MultiLineStrHandler):
        return logger.handlers[-1].level
    return logger.level if logger else logging.NOTSET


def set_logger_level(name: Union[logging.Logger, CustomLoggerAdapter, str], level: int) -> int:
    """Set the console level of a logger.

    Parameters
    ----------
    name : logging.Logger or CustomLoggerAdapter or str
        Logger object, logger adapter, or logger name. ``None`` selects the root logger.
    level : int
        Logging level to apply to the console handler. For a logger without
        a configured console handler, this sets the logger level directly.

    Returns
    -------
    int
        The level applied to the console handler or logger.
    """
    if isinstance(name, (CustomLoggerAdapter, logging.Logger)):
        logger = name
    else:
        logger = logging.getLogger(name)
    n_handlers = len(logger.handlers) if logger.handlers else 0
    if n_handlers and n_handlers <= 2 and isinstance(logger.handlers[-1], MultiLineStrHandler):
        logger.handlers[-1].setLevel(level)
        logger.handlers[-1].filters[0].level = level  # Update the filter level for the console handler
        if n_handlers == 1:
            logger.setLevel(level)
        return logger.handlers[-1].level
    logger.setLevel(level)
    return logger.level if logger else logging.NOTSET


def remove_logger(name: Optional[Union[logging.Logger, CustomLoggerAdapter, str]] = None) -> None:
    """Remove the logger object from the logging system."""  # noqa: DAR101,DAR201
    if isinstance(name, (CustomLoggerAdapter, logging.Logger)):
        logger = name
    else:
        logger = logging.getLogger(name)

    if logger:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
        _MGR_ADAPTERS.pop(logger.name, None)
        logging.Logger.manager.loggerDict.pop(logger.name, None)
