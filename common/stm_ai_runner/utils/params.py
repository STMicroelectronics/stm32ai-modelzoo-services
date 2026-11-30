###################################################################################
#   Copyright (c) 2020-2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
"""
Params utility functions

Version: 1.0

# Description

The `Params` class stores command-line parameters and provides access to the
input/output paths, logging configuration, command name, and configured logger.
The `ArgParser` class wraps `argparse.ArgumentParser` with common input,
output, verbosity, color, debug, and log-file options.

Applications can add sub-commands and command-specific arguments through
`ArgParser`, then convert the parsed namespace into a `Params` object:

```python
    parser = ArgParser(description="Example application")
    parser.add_command("run", run)
    params = parser.parse_args()
    params.set_logger()
```

The parser uses `argparse.ArgumentDefaultsHelpFormatter`, disables abbreviated
options, and displays help when sub-commands are configured but none is given.

# History

- 1.0: Initial version

"""

import logging
from pathlib import Path
import sys
from typing import Any, Union, Optional, Dict, Callable
from dataclasses import dataclass
import argparse


# from utils.exceptions import ToolsError
from .logger import get_logger, CustomLoggerAdapter


_DEFAULT_LOG_FILENAME = "default.log"


@dataclass
class Params:
    """Main object to handle the parameters"""
    # Default IO options
    input: Optional[Any] = None
    output: Optional[Any] = None

    # Debug and logging options
    log: Optional[str] = None
    verbosity: int = 0
    debug: bool = False
    color: bool = True

    _logger: Optional[Union[logging.Logger, CustomLoggerAdapter]] = None

    def __init__(self, args: Optional[argparse.Namespace] = None):
        """Constructor"""  # noqa: DAR101,DAR201
        self._args = args
        if args is not None:
            self.from_args(args)

    def from_args(self, args: argparse.Namespace):
        """Import arguments from args object"""  # noqa: DAR101,DAR201

        attr = [a for a in dir(args) if not a.startswith('_')]
        s_attr = set(attr)

        if 'input' in s_attr:
            self.input = args.input
            s_attr.remove('input')

        if 'output' in s_attr:
            self.output = args.output
            s_attr.remove('output')

        for a in s_attr:
            setattr(self, a, getattr(args, a))

    @property
    def command(self) -> str:
        """Return the command name"""
        # noqa: DAR101,DAR201
        if self._args is not None and hasattr(self._args, 'command'):
            return self._args.command
        return ''

    def set_logger(self, name: Optional[str] = None,
                   filename: Optional[Union[str, Path]] = None) -> Union[logging.Logger, CustomLoggerAdapter]:
        """Return the logger"""  # noqa: DAR101,DAR201
        if isinstance(self._logger, (logging.Logger, CustomLoggerAdapter)):
            return self._logger

        lvl_ = logging.WARNING
        if self.verbosity > 0:
            lvl_ = logging.INFO
        if self.debug:
            lvl_ = logging.DEBUG

        if self.log is not None:
            self.log = self.log if self.log != _DEFAULT_LOG_FILENAME else str(filename)

        self._logger = get_logger(name=name, level=lvl_,
                                  color=self.color, filename=self.log)
        return self._logger

    @property
    def logger(self) -> Union[logging.Logger, CustomLoggerAdapter]:
        """Return the logger"""
        # noqa: DAR101,DAR201,DAR401
        if not isinstance(self._logger, (logging.Logger, CustomLoggerAdapter)):
            raise ValueError("Logger is not set. Call set_logger() first.")
        return self._logger

    def __str__(self):
        """String representation of the object"""  # noqa: DAR101,DAR201
        desc_ = f"{self.__class__.__name__}("
        attr = [a for a in dir(self._args) if not a.startswith('_') and 'func' not in a and 'command' not in a]
        desc_ += ", ".join([f"{a}={getattr(self, a)}" for a in attr])
        return desc_ + ')'


class ArgParser():
    """Build and parse command-line arguments for an application.

    The parser provides common input/output and debug/logging options and can
    be extended with application-specific arguments. Sub-commands can be
    registered with :meth:`add_command`; when sub-commands are registered,
    one is required and its callback is stored as ``func`` in the parsed
    namespace.

    Parameters
    ----------
    description : str
        Text displayed in the parser help output.
    version : str, default='0.0.0'
        Version displayed by the ``--version`` option.
    overwrite_args : dict or None, default=None
        Optional per-option definitions used to override the defaults for the
        ``input``, ``output``, and ``verbosity`` arguments.
    prog : str or None, default=None
        Optional program name displayed in the parser help output. If not
        specified, defaults to ``sys.argv[0]``.

    Notes
    -----
    Parsed arguments are returned as a :class:`Params` object by
    :meth:`parse_args`. Options are not abbreviated, and help output includes
    argument defaults.
    """

    def __init__(self, description: str, version: str = '0.0.0',
                 overwrite_args: Optional[Dict] = None, prog: Optional[str] = None):
        """Constructor"""  # noqa: DAR101,DAR201
        self._version = version
        self._parser = argparse.ArgumentParser(description=description,
                                               formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                               prog=prog,
                                               allow_abbrev=False)
        self._subparsers: Optional[argparse._SubParsersAction] = None
        self._set_default_args(self._parser, overwrite_args)

    def _set_default_args(self,
                          parser: argparse.ArgumentParser,
                          overwrite_args: Optional[Dict] = None) -> None:
        """Set default arguments"""  # noqa: DAR101,DAR201
        overwrite_args = overwrite_args if overwrite_args is not None else {}

        input_default = {'help': 'input file path', 'type': Path, 'default': None}
        if 'input' in overwrite_args:
            input_default.update(overwrite_args.get('input', {}))
            parser.add_argument('--input', '-i', **input_default)

        output_default = {'help': 'output file path', 'type': Path, 'default': None,
                          'nargs': "?", 'const': None}
        if 'output' in overwrite_args:
            output_default.update(overwrite_args.get('output', {}))
            parser.add_argument('--output', '-o', **output_default)

        gen_grp = parser.add_argument_group('debug/log options',
                                            'Options to control the debug and logging behavior')

        verbosity_default = {'nargs': '?', 'type': int, 'choices': range(0, 3),
                             'default': 1,
                             'help': "set verbosity level", 'const': 1}
        if 'verbosity' in overwrite_args:
            verbosity_default.update(overwrite_args.get('verbosity', {}))
        gen_grp.add_argument('--verbosity', '-v',
                             **verbosity_default)

        gen_grp.add_argument('--color', action=argparse.BooleanOptionalAction,
                             default=True,
                             help='enable/disable colored output.')

        gen_grp.add_argument('--debug', action=argparse.BooleanOptionalAction,
                             default=False,
                             help='enable/disable internal log (DEBUG PURPOSE),'
                                  ' produces a lot of logs.')

        gen_grp.add_argument('--log', metavar='STR', type=str, nargs='?',
                             default=None, const='default.log',
                             help='generate a log file (DEBUG PURPOSE)')

        gen_grp.add_argument("-V", "--version", action="version",
                             version=self._version)

    def add_command(self, name: str, func: Callable, help_desc: str = '',
                    overwrite_args: Optional[Dict] = None) -> argparse.ArgumentParser:
        """Add a required sub-command to the parser.

        Parameters
        ----------
        name : str
            Name used to invoke the sub-command from the command line.
        func : Callable
            Callback associated with the sub-command. It is stored in the
            parsed namespace as ``func``.
        help_desc : str
            Short description displayed in the sub-command help output.
        overwrite_args : dict or None, default=None
            Optional overrides for the shared input, output, and verbosity
            argument definitions.

        Returns
        -------
        argparse.ArgumentParser
            The parser created for the new sub-command.

        Notes
        -----
        Calling this method creates the sub-command parser collection on the
        first invocation. When sub-commands exist, :meth:`parse_args` requires
        one to be selected.
        """
        if self._subparsers is None:
            self._subparsers = self._parser.add_subparsers(
                help='Commands to run', required=True,
                title='sub-commands',
                dest='command'        # name of the attribute in args
            )
        sub_parser: argparse.ArgumentParser = self._subparsers.add_parser(name, help=help_desc)
        self._set_default_args(sub_parser, overwrite_args)
        sub_parser.set_defaults(func=func)
        return sub_parser

    def add_argument(self, *args, **kwargs):
        """Add argument to the parser"""  # noqa: DAR101,DAR201
        self._parser.add_argument(*args, **kwargs)

    @property
    def parser(self):
        """Return the parser"""
        # noqa: DAR101,DAR201
        return self._parser

    def parse_args(self) -> Params:
        """Parse arguments"""  # noqa: DAR101,DAR201
        # If no command was provided, show help
        args = self._parser.parse_args()
        if self._subparsers is not None and not hasattr(args, "func"):
            self._parser.print_help()
            sys.exit(0)
        params: Params = Params(args)
        return params
