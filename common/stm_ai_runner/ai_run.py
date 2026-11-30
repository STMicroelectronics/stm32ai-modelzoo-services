###################################################################################
#   Copyright (c) 2020-2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
"""
CLI entry point for AI Runner
"""

import sys
import os
import time
from pathlib import Path


try:
    from stm_ai_runner import AiRunner, __version__, __title__
except ImportError:
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    try:
        from stm_ai_runner import AiRunner, __version__, __title__
    except ImportError as e:
        print('ModuleNotFoundError:', e,  # noqa: T201
              '- Update the \'PYTHONPATH\' to find the stm_ai_runner Python module.')
        sys.exit(1)

from stm_ai_runner.utils import Params, ArgParser


_DEFAULT_COM_DESC = "serial"


def _get_mode(params: Params) -> AiRunner.Mode:
    """Build the runner invocation mode from command-line parameters.

    Parameters
    ----------
    params : Params
        Parsed command-line parameters. ``io_only`` selects the input/output
        mode unless ``show_tensors`` is enabled; otherwise ``with_data``
        selects per-layer profiling with intermediate tensor data, and the
        default is per-layer profiling without data.

    Returns
    -------
    AiRunner.Mode
        The selected base mode combined with ``PERF_ONLY`` when
        ``perf_only`` is enabled and ``DEBUG`` when ``debug`` is enabled.
    """
    mode: AiRunner.Mode = AiRunner.Mode.PER_LAYER
    if params.io_only and not params.show_tensors:  # type: ignore[attr-defined]
        mode = AiRunner.Mode.IO_ONLY
    elif params.with_data:  # type: ignore[attr-defined]
        mode = AiRunner.Mode.PER_LAYER_WITH_DATA
    if params.perf_only:  # type: ignore[attr-defined]
        mode |= AiRunner.Mode.PERF_ONLY
    if params.debug:  # type: ignore[attr-defined]
        mode |= AiRunner.Mode.DEBUG
    return mode


def _process(params: Params) -> int:
    """Process"""  # noqa: DAR101,DAR201,DAR401

    # Create an AiRunner instance
    ai_runner: AiRunner = AiRunner(logger=params.logger, raise_on_error=True)
    ai_runner.connect(params.desc)  # type: ignore[attr-defined]

    params.logger.info(ai_runner)

    if params.list:  # type: ignore[attr-defined]
        for c_name in ai_runner.names:
            ai_runner.summary(name=c_name, print_fn=params.logger.info, indent=1)
        params.logger.info('')  # blank line
        ai_runner.disconnect()
        return 0

    # Create a session for the specified c-model name (or the first one if not specified)
    c_name = ai_runner.names[0] if not params.name else params.name  # type: ignore[attr-defined]
    session = ai_runner.session(c_name)

    params.logger.info("Creating a session with '%s'", session.name)

    session.summary(print_fn=params.logger.info, indent=1)

    # Run the c-model with random data
    params.logger.info(f'Running c-model "{c_name}" with random '
                       f'data (b={params.batch})..')  # type: ignore[attr-defined]

    inputs = ai_runner.generate_rnd_inputs(session.name, batch_size=params.batch)  # type: ignore[attr-defined]
    outputs, profiler = session.invoke(inputs, mode=_get_mode(params))
    ai_runner.print_profiling(inputs, profiler, outputs,
                              print_fn=params.logger.info,
                              indent=1, tensor_info=params.show_tensors)  # type: ignore[attr-defined]

    # Disconnect the AiRunner connection
    ai_runner.disconnect()

    return 0


def ai_run_main() -> int:
    """Main function for AI Runner"""  # noqa: DAR101,DAR201,DAR401

    desc = f"CLI for {__title__} v{__version__}"
    over_args = {}

    # Create the argument parser
    parser = ArgParser(description=desc,
                       prog=Path(__file__).stem,
                       version=f"v{__version__}",
                       overwrite_args=over_args)

    parser.add_argument('-l', '--list', action='store_const',
                        const=True, default=False,
                        help='list the available c-models and exit.')

    parser.add_argument('--desc', '-d', metavar='STR', type=str,
                        help='connection descriptor', default=_DEFAULT_COM_DESC)

    parser.add_argument('--name', '-n', metavar='STR', type=str,
                        help='c-model name', default=None)

    parser.add_argument('--batch', '-b', metavar='INT', type=int, help='batch_size', default=2)

    parser.add_argument('--perf-only', action='store_true', help="without data transfer")
    parser.add_argument('--io-only', action='store_true', help="without intermediate values")
    parser.add_argument('--with-data', action='store_true', help="dump intermediate values")

    parser.add_argument('--show-tensors', action='store_true', help="display tensor info")

    # Parse arguments
    params: Params = parser.parse_args()
    params.set_logger(filename=Path(__file__).stem + '.log')

    params.logger.debug(f"{str(params)}")

    # Call the function associated with the chosen command
    res = -1  # default return value
    start = time.perf_counter()
    try:
        params.logger.debug(f"{desc} [command: '{params.command}']")
        res = _process(params)
    except Exception as e:   # pylint: disable=broad-except
        params.logger.exception(e, stack_info=False, exc_info=params.debug)
    finally:
        end = time.perf_counter()
        params.logger.info(f":R:Execution time: {end - start:.3f} seconds")
    return res


if __name__ == '__main__':
    sys.exit(ai_run_main())
