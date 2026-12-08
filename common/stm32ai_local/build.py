###################################################################################
#   Copyright (c) 2022 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################
"""
STM AI driver - C-project Updater/Builder
"""

import os
import sys
import logging
import glob
import shutil
import re
from typing import Optional, List, Union, Any
from pathlib import Path
import tempfile

from .session import STMAiSession
from .board_config import STMAiBoardConfig
from .utils import run_shell_cmd, STMAICOptionError, _LOGGER_NAME_, STMAICToolsError
from .stm32_tools import STM32_TOOLS as STM32Tools
from .stm32_tools import get_stm32_board_interfaces

logger = logging.getLogger(_LOGGER_NAME_)


_EXT_FILE = ('.c', '.h', '.txt', '.raw')
_STM_AI_LIB_PATTERN = r'(lib)?NetworkRuntime[0-9]{3,}_[A-Za-z0-9]{3,}_[A-Z]{3,}.a'
_STM_AI_LIB_VERSION_PATTERN = r'NetworkRuntime([0-9]{3,})'
_STM_AI_LIB_UPDATE_PATTERN = r'((lib)?NetworkRuntime)[0-9]{3,}(_[A-Za-z0-9]{3,}_[A-Z]{3,}.a)'
_STM_AI_LIB_FILE_PATTERN = r'NetworkRuntime[0-9]{3,}_[A-Za-z0-9]{3,}_[A-Z]{3,}.a'


def _get_file_and_subdirectory(root_dir: Union[str, Path]):
    """Return list of files/dirs from a given root directory"""

    root_dir = Path(root_dir).resolve()
    if not root_dir.name or not root_dir.is_dir():
        if root_dir.is_file():
            return [root_dir], []
        return [], []
    dirs = []
    files = []
    for item in glob.glob(os.path.join(root_dir, r'**/*'), recursive=True):  # type:Union[Path, str]
        item = Path(item)
        if item.is_dir():
            dirs.append(item)
        elif item.suffix in _EXT_FILE:
            files.append(item)
    return files, dirs


def _copy_tree(src, dst):
    """Recursively copy an entire directory tree rooted at src to a directory named dst"""
    # WA of shutil.copytree() before Python3.8+ to be able to copy a directory to
    # a directory already existed.
    # https://stackoverflow.com/questions/1868714/how-do-i-copy-an-entire-directory-of-files-into-an-existing-directory-using-pyth
    # - if dst doesn't exist, it is created
    # - if a file from src already exists in dst, the file in dst is overwritten
    # - files already existing in dst which don't exist in src are preserved
    # - Symlinks inside src are copied as symlinks, they are not resolved before copying.
    dst.mkdir(parents=True, exist_ok=True)
    for item in os.listdir(src):
        src_d = src / item
        dest_d = dst / item
        if src_d.is_dir():
            _copy_tree(src_d, dest_d)
        else:
            shutil.copy2(str(src_d), str(dest_d))


def _remove_tree(dst):
    """Remove current directory and sub_directories"""
    shutil.rmtree(dst, ignore_errors=True)


def _update_cube_ide_cproject(prj_dir: str, stm_ai_lib: str):
    """Update the cube.ide cproject file"""
    c_project = os.path.join(prj_dir, '.cproject')
    if os.path.isfile(c_project):
        with open(c_project, 'r+', encoding='utf-8') as c_prj_file:
            file_data = c_prj_file.read()
            if re.search(_STM_AI_LIB_PATTERN, file_data):
                # Replace only STEdgeAI version number in lib name
                version_match = re.search(_STM_AI_LIB_VERSION_PATTERN, stm_ai_lib)
                if version_match:
                    new_version = version_match.group(1)
                    updated_libs = set()
                    def _replace_version(m):
                        updated = m.group(1) + new_version + m.group(3)
                        updated_libs.add(updated)
                        return updated
                    n_file_data = re.sub(
                        _STM_AI_LIB_UPDATE_PATTERN,
                        _replace_version,
                        file_data
                    )
                    for lib in updated_libs:
                        logger.info(f' -> updating cproject file with \"{lib}\"')
                else:
                    n_file_data = re.sub(_STM_AI_LIB_PATTERN, stm_ai_lib, file_data)
                    logger.info(f' -> updating cproject file with \"{stm_ai_lib}\"')
                c_prj_file.truncate(0)
                c_prj_file.seek(0)
                c_prj_file.write(n_file_data)
            else:
                logger.error(f' -> no stedgeai library found in the cproject file, unable to update it!')
                raise STMAICToolsError('STM32CubeIDE build failed!')


def _update_lib_reference_file(ref_file: str, stm_ai_lib: str):
    """Update the STEdgeAI runtime lib version referenced by a build file (e.g. a CMake file)"""
    ref_path = Path(ref_file)
    if not ref_path.is_file():
        logger.error(f' -> runtime lib reference file not found: "{ref_path}"')
        raise STMAICToolsError('Build failed: unable to update the runtime library reference!')

    version_match = re.search(_STM_AI_LIB_VERSION_PATTERN, stm_ai_lib)
    file_data = ref_path.read_text(encoding='utf-8')
    if not version_match or not re.search(_STM_AI_LIB_PATTERN, file_data):
        logger.error(f' -> no stedgeai library found in "{ref_path}", unable to update it!')
        raise STMAICToolsError('Build failed: unable to update the runtime library reference!')

    new_version = version_match.group(1)
    new_data = re.sub(_STM_AI_LIB_UPDATE_PATTERN,
                      lambda m: m.group(1) + new_version + m.group(3),
                      file_data)
    if new_data != file_data:
        logger.info(f' -> updating "{ref_path.name}" with STEdgeAI runtime version {new_version}')
        ref_path.write_text(new_data, encoding='utf-8')


def _update_source_tree(session: STMAiSession, user_files: Union[str, List[str], Path, List[Path]]) -> str:
    """Update the source tree"""

    conf = session.board.config

    if not conf.templates:
        if session.renderer_params() or user_files:
            logger.warning('"templates" property is empty, src tree is not updated!')
        return ''

    # build the list of updating operations
    operations = {}
    for item in conf.templates:
        src, dest, mode = item
        dest = Path(dest)
        tag = dest.name if (not src or mode == 'stm.ai.renderer') else src
        operations[tag] = [Path(src), dest, mode, dest.stem]

    # updated files/dir from the session
    s_files, s_dirs = _get_file_and_subdirectory(session.generated_dir)

    # updated files/dir from the user_files
    if isinstance(user_files, list):
        u_files, u_dirs = [], []
        for item in user_files:
            u_fs, u_ds = _get_file_and_subdirectory(item)
            u_files.extend(u_fs)
            u_dirs.extend(u_ds)
    else:
        u_files, u_dirs = _get_file_and_subdirectory(user_files)

    # process specific case, 'generated' directory
    for cdt_dir in u_dirs:
        if cdt_dir.name == 'generated':
            nu_files, nu_dirs = _get_file_and_subdirectory(cdt_dir)
            u_dirs.remove(cdt_dir)  # pylint: disable=modified-iterating-list
            u_files.extend(nu_files)
            u_dirs.extend(nu_dirs)
            break

    # user files are used before session files
    s_files_idx = len(u_files)
    s_dirs_idx = len(u_dirs)
    u_files.extend(s_files)
    u_dirs.extend(s_dirs)

    # check if a STM.AI lib is provided
    stm_ai_lib = ''
    for cdt_dir in u_dirs:
        logger.debug(f' -> searching stm.ai lib in \"{cdt_dir}\"')
        cdt_dir = Path(cdt_dir)
        for entry in cdt_dir.iterdir():
            if re.search(_STM_AI_LIB_PATTERN, str(entry)):
                stm_ai_lib = Path(entry).name
                logger.debug(f' found \"{stm_ai_lib}\"')
                break
        if stm_ai_lib:
            break

    # execute the operations
    count = 0
    not_updated = []
    for key, val in operations.items():
        src, dest, mode, _ = val
        cur_count = count
        if mode in ('copy', 'copy-file'):
            found = False
            for idx, cdt_file in enumerate(u_files):
                if key == cdt_file.name:
                    tag = 'u' if idx < s_files_idx else 's'
                    logger.info(f' -> {tag}:copying file.. "{key}" to {dest}')
                    logger.debug(f'    src="{cdt_file}"')
                    if dest.suffix == '.raw':
                        dest = dest.with_suffix('.bin')
                    shutil.copy(cdt_file, dest)
                    count += 1
                    found = True
                    break
            # Second chance to find the file in the session generated dir
            if found == False:
                pattern_file = os.path.join(session.generated_dir, "**", key)
                cdt_file = glob.glob(pattern_file, recursive=True)
                if len(cdt_file) == 1:
                    cdt_file = Path(cdt_file[0])
                    logger.info(f' -> {tag}:copying file.. "{key}" to {dest}')
                    logger.debug(f'    src="{cdt_file}"')
                    shutil.copy(cdt_file, dest)
                    count += 1

        elif mode in 'stm.ai.renderer':
            if session.renderer_params():
                logger.info(f' -> rendering.. "{key}" to {dest}')
                logger.debug(f'    src="{src}"')
                session.render(str(src), str(dest))
                count += 1
        elif 'copy-dir' in mode:
            for idx, cdt_dir in enumerate(u_dirs):
                if key == cdt_dir.name:
                    tag = 'u' if idx < s_dirs_idx else 's'
                    if 'no-delete' not in mode:
                        if os.path.isdir(dest) and os.listdir(dest):
                            logger.info(f' -> {tag}:removing dir.. {dest}')
                            _remove_tree(dest)
                    logger.info(f' -> {tag}:copying dir.. "{key}" to {dest}')
                    logger.debug(f'    src="{cdt_dir}"')
                    _copy_tree(cdt_dir, dest)
                    count += 1
                    break
        else:
            logger.debug(f' -> "{key}" (mode="{mode}") not supported!')
        if count == cur_count:
            not_updated.append(key)

    # Update stedgeai-lib
    project_path = session.board.config.cwd
    src = Path(session.generated_dir) / 'stedgeai-lib'

    # Locate lib_parent — the stedgeai-lib root inside the application project's
    # Middlewares tree — so we can replace Lib/ with the freshly generated one.
    # cproject_location is resolved early to an absolute path: without resolve()
    # a relative value like '../application_code/…/STM32CubeIDE' makes glob()
    # traverse unintended directories (including '.' → generated stedgeai-lib).
    lib_parent = None
    conf = session.board.config
    cproject_location = Path(getattr(conf, 'cproject_location', project_path)).resolve()

    # For CMake-based projects the configuration file explicitly provides the stedgeai-lib folder
    explicit_lib_location = getattr(conf, 'stedgeai_lib_location', '')
    if explicit_lib_location:
        lib_parent = Path(explicit_lib_location).resolve()
        if not lib_parent.is_dir():
            logger.error(f' -> "stedgeai_lib_location" is not a directory: "{lib_parent}"')
            raise STMAICToolsError('stedgeai-lib directory not found, unable to update it!')
    else:
        logger.info(f' -> searching for pre-existing stedgeai-lib from "{cproject_location}"')

    # Strategy 1 (preferred): read the .cproject file.  Eclipse CDT records the
    # exact library-search-path (e.g. "../../Middlewares/ST/stedgeai-lib/Lib/GCC/…")
    # relative to the build-output directory, giving us a deterministic answer
    # regardless of how many matching .a files exist elsewhere in the tree.
    cproject_file = cproject_location / '.cproject'
    if not lib_parent and cproject_file.is_file():
        cproject_config = getattr(conf, 'cproject_config', '')
        build_out_dir = cproject_location / cproject_config
        with open(cproject_file, 'r', encoding='utf-8') as fp:
            cproj_text = fp.read()
        # Pattern 1: clean relative path  value="../../Middlewares/ST/stedgeai-lib/…"
        # Strict alphanumeric segments exclude the CDT compound-defaults attribute
        # (value="com.st.…") and quirky Release paths that start with ".././".
        m = re.search(r'value="((?:\.\./)+(?:[A-Za-z0-9][A-Za-z0-9_\-]*/)*stedgeai-lib)(?:/[^"]*)?\"', cproj_text)
        if m:
            candidate = (build_out_dir / m.group(1)).resolve()
            if candidate.is_dir():
                lib_parent = candidate
        # Pattern 2: Eclipse workspace-relative  ${workspace_loc:/ProjName/…/stedgeai-lib/…}
        if not lib_parent:
            m = re.search(r'workspace_loc:/[^/]+(/(?:[^/"\s|]+/)*stedgeai-lib)', cproj_text)
            if m:
                rel_path = m.group(1).lstrip('/')
                for ancestor in cproject_location.parents:
                    candidate = (ancestor / rel_path).resolve()
                    if candidate.is_dir() and any(candidate.rglob('*.a')):
                        lib_parent = candidate
                        break
        # Pattern 3: STM32N6 projects use "Middlewares/ST/AI" instead of "stedgeai-lib"
        # e.g. value="../../../../Middlewares/ST/AI/Lib/GCC/ARMCortexM55"
        if not lib_parent:
            m = re.search(r'value="((?:\.\./)+(?:[A-Za-z0-9][A-Za-z0-9_\-]*/)*Middlewares/ST/AI)(?:/[^"]*)?\"', cproj_text)
            if m:
                candidate = (build_out_dir / m.group(1)).resolve()
                if candidate.is_dir():
                    lib_parent = candidate

    # Strategy 2 (fallback): find the pre-existing .a that matches the same
    # CPU/toolchain variant as the newly generated one (e.g. _CM33_GCC.a).
    # Search is deliberately scoped to the immediate project root (cproject parent)
    # and restricted to paths containing 'Middlewares' so that stale archival
    # copies in Utils/Deploy/… are not mistaken for the live library.
    if not lib_parent:
        new_a = next(src.rglob('*.a'), None)
        if new_a:
            m = re.match(r'(?:lib)?NetworkRuntime\d+((?:_[A-Za-z0-9+]+)+\.a)$', new_a.name)
            if m:
                suffix = m.group(1)  # e.g. "_CM33_GCC.a"
                project_root = cproject_location.parent
                for match in sorted(project_root.glob(f'**/*{suffix}')):
                    if 'Middlewares' not in match.parts:
                        continue
                    for p in match.parents:
                        if p.name == 'Lib':
                            lib_parent = p.parent
                            break
                    if lib_parent:
                        break

    # lib_parent is the stedgeai-lib folder of the GettingStarted
    if not lib_parent:
        logger.error(f' -> stedgeai-lib directory not found in the cube ide project, unable to update it!')
        raise STMAICToolsError('STM32CubeIDE build failed!')

    logger.info(f' -> updating stedgeai-lib at "{lib_parent}" from "{src}"')

    # Record existing Npu/Devices subdirs before update so we can prune any
    # new device folders added by the cloud package.
    existing_npu_devices = set()
    npu_devices_dir = lib_parent / 'Npu' / 'Devices'
    if npu_devices_dir.is_dir():
        existing_npu_devices = {d.name for d in npu_devices_dir.iterdir() if d.is_dir()}

    # Selective update strategy: only fully replace Lib/ (old .a removed, new
    # ones copied in); overlay everything else so project-specific directories
    # (Misc/, Reloc/, SystemPerformance/) that are absent from the cloud package
    # are preserved.
    _remove_tree(lib_parent / 'Lib')
    for src_item in src.iterdir():
        if os.path.isdir(src_item):
            _copy_tree(src_item, lib_parent / src_item.name)
        elif os.path.isfile(src_item):
            shutil.copy2(src_item, lib_parent / src_item.name)

    # Remove Npu/Devices subdirs that are new (not present before) — the project
    # has no include paths for them and they would break compilation.
    if existing_npu_devices:
        new_npu_devices_dir = lib_parent / 'Npu' / 'Devices'
        if new_npu_devices_dir.is_dir():
            for device_dir in list(new_npu_devices_dir.iterdir()):
                if device_dir.is_dir() and device_dir.name not in existing_npu_devices:
                    logger.info(f' -> removing unknown Npu device dir: {device_dir.name}')
                    _remove_tree(device_dir)

    return stm_ai_lib


def _programm_dev_board(config, series:str="", serial_number=None):
    """Call the flash command"""
    logger.info(f'flashing.. {config.name} {config.board}')
    cmd_line = config.flash_cmd

    if isinstance(cmd_line, list):
        str_args = ' '.join([str(x) for x in config.flash_cmd])
    else:
        str_args = config.flash_cmd

    class ParserErrorCube():
        """Parser of the --connect command"""

        def __init__(self):
            self._line_error = ''

        @property
        def error(self):
            """Return info"""
            return self._line_error

        def __call__(self, line):
            if line and 'error' in line.lower():
                self._line_error = line

    parser = None
    if (STM32Tools().CUBE_PROGRAMMER in str_args) or config.use_cube_prog:
        # check if valid board is connected (ST-Link SWD mode)
        parser = ParserErrorCube()
        res_code = False
        if serial_number:
            logger.info(f'using the supplied stlink_serial_number: {serial_number}')
            st_links = [{'sn': serial_number, 'board': config.board[0]}]
        else:
            st_links, _ = get_stm32_board_interfaces(series)
        warning_msg = 'board programming is SKIPPED!'

        def _connected_boards(st_links):
            for index_enum, st_link in enumerate(st_links):
                msg_ = ' id={}    board={}, sn={}'.format(index_enum, st_link['board'], st_link['sn'])
                logger.warning(msg_)

        if not st_links:
            logger.warning(warning_msg)
            msg_ = ' -> No valid STM32 development board is connected (ST-LINK/swd port)..'
            logger.warning(msg_)
            return 1
        # if sn is not defined, find the first sn associated to the board name if available
        found = None
        if isinstance(config.board, list):
            list_boards = [name.lower() for name in config.board]
        else:
            list_boards = config.board.lower()
        for st_link in st_links:
            if st_link['board'].lower() in list_boards:
                found = st_link['sn']
                break
        if config.board and not found:
            logger.warning(warning_msg)
            msg_ = f' -> no {config.board} board is connected (ST-LINK/swd port). '
            logger.warning(msg_)
            _connected_boards(st_links)

            # """ Get approval to flash to the connected board"""
            # if len(st_links) == 1:
            #     if sys.stdin.isatty():
            #         msg_ = f'Do you confirm you want to flash the {st_links[0]["board"]} board? yes/no: '
            #         flash_anyway = input(msg_)
            #     else:
            #         flash_anyway = sys.stdin.readline().rstrip()
            #     if flash_anyway.lower() in ["yes", "y"]:
            #         found = st_link['sn']
            #         logger.warning("You can add your board in the section board in the stmaic_*.conf you're deploying to skip prompt")
            #     else:
            #         found = None
            #         return 1
            # # """ Choose one of the connected board"""
            # else:
            #     if sys.stdin.isatty():
            #         msg_ = f'Do you want to flash one of the board? Enter the board id or False: '
            #         index_board = input(msg_)
            #     else:
            #         index_board = sys.stdin.readline().rstrip()
            #     if index_board.isnumeric():
            #         found = st_links[int(index_board)]['sn']
            #         logger.warning("You can add your board in the section board in the stmaic_*.conf you're deploying to skip prompt")
            #     else:
            #         found = None
            #         return 1
            """ Get approval to flash to the connected board"""
            if len(st_links) == 1:
                flash_anyway = sys.stdin.readline().rstrip()
                if flash_anyway.lower() in ["yes", "y"]:
                    found = st_link['sn']
                    logger.warning("You can add your board in the section board in the stmaic_*.conf you're deploying to skip prompt")
                else:
                    found = None
                    return 1
            # """ Choose one of the connected board"""
            else:
                index_board = sys.stdin.readline().rstrip()
                if index_board.isnumeric():
                    found = st_links[int(index_board)]['sn']
                    logger.warning("You can add your board in the section board in the stmaic_*.conf you're deploying to skip prompt")
                else:
                    found = None
                    return 1
                
        serial_number = found if not serial_number else serial_number
        if len(st_links) > 1 and not serial_number:
            logger.warning(warning_msg)
            msg_ = ' -> muliple STM32 development boards are connected (ST-LINK/swd port). '
            msg_ += 'Please, set the serial number ("serial_number" argument)'
            logger.warning(msg_)
            _connected_boards(st_links)
            return 1
        if serial_number:
            found = False
            for st_link in st_links:
                if st_link['sn'] == serial_number:
                    found = True
                    break
            if not found:
                logger.warning(warning_msg)
                msg_ = f' -> provided serial number "{serial_number}" is invalid'
                logger.warning(msg_)
                _connected_boards(st_links)
                return 1

        if series == "stm32n6" and serial_number:
            if hasattr(config, 'extract_ecblob_cmd') and hasattr(config, 'make_binary_cmd'):
                cmd_line_extract_ecblob = config.extract_ecblob_cmd
                cmd_line_make_binary = config.make_binary_cmd

                if isinstance(cmd_line_extract_ecblob, list):
                    str_args_extract_ecblob = ' '.join([str(x) for x in config.extract_ecblob_cmd])
                else:
                    str_args_extract_ecblob = config.extract_ecblob_cmd
                if isinstance(cmd_line_make_binary, list):
                    str_args_make_binary = ' '.join([str(x) for x in config.make_binary_cmd])
                else:
                    str_args_make_binary = config.make_binary_cmd

                res_code, _ = run_shell_cmd(str_args_extract_ecblob,
                            cwd=config.cwd,
                            logger=logger,
                            parser=parser)
                res_code, _ = run_shell_cmd(str_args_make_binary,
                            cwd=config.cwd,
                            logger=logger,
                            parser=parser)

            cmd_line_sign = config.sign_cmd
            if isinstance(cmd_line_sign, list):
                str_args_sign = ' '.join([str(x) for x in config.sign_cmd])
            else:
                str_args_sign = config.sign_cmd

            res_code, _ = run_shell_cmd(str_args_sign,
                        cwd=config.cwd,
                        logger=logger,
                        parser=parser)

        if res_code or (parser and parser.error):
            logger.error(f'Board programming failed: "{parser.error}"')
            raise STMAICToolsError('Board programming failed!')
        port = re.search('port=swd', str_args, re.IGNORECASE)
        if port and serial_number:
            if hasattr(config, 'external_loader'):
                path_external_loader = os.path.join(os.path.dirname(shutil.which(STM32Tools().CUBE_PROGRAMMER)), "ExternalLoader/", config.external_loader)
                if series == "stm32n6":
                    mode = re.search('mode=HOTPLUG', str_args, re.IGNORECASE)
                    hardRst = re.search('-hardRst', str_args, re.IGNORECASE)
                    # Keep -hardRst: without a reset before each write, a second programmer
                    # session fails with "failed to erase memory" on the external flash.
                    str_args = str_args[:mode.start()+12] + f' sn={str(serial_number)} '+ " --extload " + path_external_loader + " " + str_args[hardRst.start():]
                else:
                    str_args = str_args[:port.start()] + f'port=swd sn={str(serial_number)} ' + str_args[port.end() + 1:] + " --extload " + path_external_loader
            else:
                    str_args = str_args[:port.start()] + f'port=swd sn={str(serial_number)} ' + str_args[port.end() + 1:]

    # logger.debug(' {}'.format(str_args))
    res_code, _ = run_shell_cmd(str_args,
                  cwd=config.cwd,
                  logger=logger,
                  parser=parser)
    if res_code or (parser and parser.error):
        logger.error(f'Board programming failed: "{parser.error}"')
        raise STMAICToolsError('Board programming failed!')

    if series == "stm32n6" and serial_number:
        cmd_line_network_data = config.flash_network_data_cmd

        if isinstance(cmd_line_network_data, list):
            str_args_network_data = ' '.join([str(x) for x in config.flash_network_data_cmd])
        else:
            str_args_network_data = config.flash_network_data_cmd

        mode = re.search('mode=HOTPLUG', str_args_network_data, re.IGNORECASE)
        hardRst = re.search('-hardRst', str_args_network_data, re.IGNORECASE)

        str_args_network_data = str_args_network_data[:mode.start()+12] + f' sn={str(serial_number)}' + " --extload " + path_external_loader + " " + str_args_network_data[hardRst.start():]

        res_code, _ = run_shell_cmd(str_args_network_data,
                    cwd=config.cwd,
                    logger=logger,
                    parser=parser)
        if res_code or (parser and parser.error):
            logger.error(f'Board programming failed: "{parser.error}"')
            raise STMAICToolsError('Board programming failed!')

        if hasattr(config, 'flash_ecblob_cmd'):
            cmd_line_ecblob = config.flash_ecblob_cmd

            if isinstance(cmd_line_ecblob, list):
                str_args_ecblob = ' '.join([str(x) for x in config.flash_ecblob_cmd])
            else:
                str_args_ecblob = config.flash_ecblob_cmd

            mode = re.search('mode=HOTPLUG', str_args_ecblob, re.IGNORECASE)
            hardRst = re.search('-hardRst', str_args_ecblob, re.IGNORECASE)

            str_args_ecblob = str_args_ecblob[:mode.start()+12] + f' sn={str(serial_number)}' + " --extload " + path_external_loader + " " + str_args_ecblob[hardRst.start():]

            res_code, _ = run_shell_cmd(str_args_ecblob,
                        cwd=config.cwd,
                        logger=logger,
                        parser=parser)
            if res_code or (parser and parser.error):
                logger.error(f'Board programming failed: "{parser.error}"')
                raise STMAICToolsError('Board programming failed!')

        cmd_line_fsbl = config.flash_fsbl_cmd
        if isinstance(cmd_line_fsbl, list):
            str_args_fsbl = ' '.join([str(x) for x in config.flash_fsbl_cmd])
        else:
            str_args_fsbl = config.flash_fsbl_cmd
        mode = re.search('mode=HOTPLUG', str_args_fsbl, re.IGNORECASE)
        hardRst = re.search('-hardRst', str_args_fsbl, re.IGNORECASE)

        str_args_fsbl = str_args_fsbl[:mode.start()+12] + f' sn={str(serial_number)}' + " mode=HOTPLUG" + " --extload " + path_external_loader + " " + str_args_fsbl[hardRst.start():]

        res_code, _ = run_shell_cmd(str_args_fsbl,
                    cwd=config.cwd,
                    logger=logger,
                    parser=parser)

    if parser and parser.error:
        logger.error(f'Board programming failed: "{parser.error}"')
        raise STMAICToolsError('Board programming failed!')

def _makefile_builder(session: STMAiSession, conf: Any,
                      user_files: Union[str, List[str], Path, List[Path]],
                      no_templates: bool, serial_number: str, no_flash: bool):
    """Makefile builder engine"""

    logger.debug(' cwd=%s', str(conf.cwd))

    if hasattr(conf, 'clean_cmd'):
        logger.info(f'cleaning.. {conf.name}')
        # logger.debug(' {}'.format(conf.clean_cmd))
        run_shell_cmd(conf.clean_cmd,
                      cwd=conf.cwd,
                      logger=logger)

    update_c_files = not no_templates and not conf.no_templates
    if update_c_files:
        logger.info(f'updating.. {conf.name}')
        stm_ai_lib = _update_source_tree(session, user_files)
        if stm_ai_lib:
            for ref_file in getattr(conf, 'runtime_lib_ref_files', []):
                _update_lib_reference_file(ref_file, stm_ai_lib)

    if hasattr(conf, 'build_cmd'):
        logger.info(f'building.. {conf.name}')
        # logger.debug(' {}'.format(conf.build_cmd))
        res_code, _ = run_shell_cmd(conf.build_cmd,
                                    cwd=conf.cwd,
                                    logger=logger)
        if res_code:
            raise STMAICToolsError(f'Build failed (command returned {res_code})!')

    if hasattr(conf, 'flash_cmd') and not no_flash:
        res_code = _programm_dev_board(conf, session.series, serial_number=serial_number)
        if res_code:
            raise STMAICToolsError('Board programming failed!')


def _cube_ide_builder(cube_ide_exe: str, session: STMAiSession, conf: Any,
                      user_files: Union[str, List[str], Path, List[Path]],
                      no_templates: bool, serial_number: str, no_flash: bool):
    """STM32 Cube IDE builder engine"""

    logger.debug(' cwd=%s', str(conf.cwd))

    prj_dir = os.path.abspath(conf.cproject_location)

    class ParserErrorCubeIde():
        """Parser error Cube IDE"""

        def __init__(self):
            self._line_error = ''

        @property
        def error(self):
            """Return info"""
            return self._line_error

        def __call__(self, line):
            if line and 'no config matched' in line.lower():
                self._line_error = line

    with tempfile.TemporaryDirectory() as tmpdirname:
        ws_dir = tmpdirname

        update_c_files = not no_templates and not conf.no_templates
        if update_c_files:
            logger.info(f'updating.. {conf.name}')
            stm_ai_lib = _update_source_tree(session, user_files)
        if stm_ai_lib and not session.board.stm_ai_version.is_valid():
            _update_cube_ide_cproject(prj_dir, stm_ai_lib)

        parser = ParserErrorCubeIde()
        logger.info(f'building.. {conf.name}')
        cmd = [cube_ide_exe]
        cmd.extend(['--launcher.suppressErrors', '-nosplash'])
        cmd.extend(['-application org.eclipse.cdt.managedbuilder.core.headlessbuild'])
        cmd.extend(['-import', f'{prj_dir}'])
        cmd.extend(['-data', f'{ws_dir}', '-cleanBuild', f'"{conf.cproject_name}/{conf.cproject_config}"'])
        res_code, _ = run_shell_cmd(cmd,
                      cwd=conf.cwd,
                      logger=logger,
                      parser=parser)
        if res_code or (parser and parser.error):
            logger.error(f'STM32CubeIDE build failed: "{parser.error}"')
            raise STMAICToolsError('STM32CubeIDE build failed!')

        if hasattr(conf, 'flash_cmd') and not no_flash:
            res_code = _programm_dev_board(conf, session.series, serial_number=serial_number)
            if res_code:
                raise STMAICToolsError('Board programming failed!')


def cmd_build(
        session: STMAiSession,
        target: Optional[Union[STMAiBoardConfig, None]] = None,
        user_files: Union[str, List[str], Path, List[Path]] = '',
        no_flash: bool = False,
        **kwargs
):
    """Build service"""

    serial_number = kwargs.pop('serial_number', None)
    no_templates = kwargs.pop('no_templates', False)

    if target and session.board and session.board != target:
        raise STMAICOptionError("Board configuration object is different...", idx=1)

    if not target and not session.board:
        raise STMAICOptionError("Board configuration object should be provided...", idx=2)

    board = target if target else session.board
    session.set_board(board)

    used_conf = board.config

    if (session.stm_ai_version != board.stm_ai_version) and board.stm_ai_version.is_valid():
        logger.warning('deployment is SKIPPED !')
        logger.warning(f'  STM.AI version are differents.. {session.stm_ai_version} != {board.stm_ai_version}')
        return

    logger.info('deploying the c-project.. %s', str(board))

    if used_conf.builder == 'stm32_cube_ide':

        cube_ide_exe = STM32Tools().get_cube_ide()
        if not cube_ide_exe:
            logger.error('STM32_CUBE_IDE_EXE should be set')
            return

        _cube_ide_builder(cube_ide_exe[0], session, used_conf,
                          user_files, no_templates,
                          serial_number, no_flash)

        if used_conf.linked_conf and used_conf.linked_conf != used_conf.name:
            prev = used_conf.name
            used_conf = board.set_config(used_conf.linked_conf)
            _cube_ide_builder(cube_ide_exe[0], session, used_conf,
                              user_files, no_templates,
                              serial_number, no_flash)
            board.set_config(prev)

    elif used_conf.builder == 'makefile':

        _makefile_builder(session, used_conf, user_files, no_templates,
                          serial_number, no_flash)

    else:
        raise STMAICToolsError(f'Unsupported toolchain : {used_conf.builder}')