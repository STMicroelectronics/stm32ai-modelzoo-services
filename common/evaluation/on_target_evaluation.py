# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from omegaconf import DictConfig
import pandas as pd
import math
import os
import subprocess
import sys
import shlex
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import mlflow
import platform


def _validate_data_args(batch_size: int) -> str:
    """
    Builds the stedgeai validate data-selection flag: N self-generated random samples (-b)
    instead of a single degenerate one (with n=1 the Cross accuracy report's cos is
    mathematically always +-1 for single-sample regression models).
    """
    return f'-b {batch_size} '


def _get_os_dir() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    elif sys.platform.startswith("linux"):
        return "linux"
    elif sys.platform == "darwin":
        if platform.machine().lower() in ("arm64", "aarch64"):
            return "macarm"
        return "mac"
    else:
        raise RuntimeError(f"Unsupported OS: {sys.platform}")


def gen_load_val(cfg: DictConfig, model: object=None) -> None:
    """
    Generates the model to be loaded on the stm32n6 device using stedgeai core,
    then loads it and validates in on the device if required.

    Args:
        cfg: Configuration dictionary.

    Returns:
        None
    """
    
    # Configuration information extraction
    model_path = os.path.realpath(getattr(model, 'model_path', cfg.model.model_path))
    mlflow.log_param('target', cfg.evaluation.target)
    if "evaluation" in cfg:
        profile = cfg.evaluation.profile
        input_type = cfg.evaluation.input_type
        output_type = cfg.evaluation.output_type
        input_chpos = cfg.evaluation.input_chpos
        output_chpos = cfg.evaluation.output_chpos
        evaluation_target = cfg.evaluation.target
        batch_size = cfg.evaluation.batch_size or 10
    else:
        profile = "default"
        input_type = "uint8"
        output_type = "float32"
        input_chpos = "chlast"
        output_chpos = "chlast"
        evaluation_target = "host"
        batch_size = 10
  
    print("evaluation_target : ",evaluation_target)
    # --input-data-type/--output-data-type only accept float32|int8|uint8; omit for int16 (w8a16 models
    # already declare int16 natively at their QDQ graph boundary, no explicit conversion flag needed)
    input_type_flag = f'--input-data-type {input_type} ' if input_type in ("float32", "int8", "uint8") else ''
    output_type_flag = f'--output-data-type {output_type} ' if output_type in ("float32", "int8", "uint8") else ''
    # Then Depending on the targetted evaluation on device, execute on the host (TFLite interpreter), on the host emulating STM32 MCU device or on the STM32N6 device
    if profile != "auto_valid":
        if evaluation_target.lower()=="stedgeai_n6":
            print("stedgeai_n6 validation")
            stedgeai_path = os.path.realpath(cfg.tools.stedgeai.path_to_stedgeai)
            root_path = os.path.dirname(os.path.dirname(os.path.dirname(stedgeai_path)))
            os_dir = _get_os_dir()
            loader_path = os.path.join(root_path, 'Utilities', 'scripts', 'N6_scripts', 'n6_loader.py').replace("\\", '/')
            neural_art_json = os.path.join(
                root_path,
                'Utilities',
                os_dir,
                'targets',
                'stm32',
                'resources',
                'NPU',
                'STM32N6xx',
                'neural_art.json'
            ).replace("\\", '/')
            stedgeai_exe = f'{stedgeai_path}'
            loader = f'{loader_path}'
            os.chdir(os.path.dirname(loader))
            # Generates of model to be flashed on the stm32n6 device
            exec_string = f'{stedgeai_exe} generate --c-api st-ai --model {model_path} --target stm32n6 ' +\
                        f'--st-neural-art {profile}@{neural_art_json} ' +\
                        input_type_flag +\
                        output_type_flag +\
                        f'--inputs-ch-position {input_chpos} ' +\
                        f'--outputs-ch-position {output_chpos} '
            args = shlex.split(exec_string, posix="win" not in sys.platform)
            subprocess.run(args, check=True)
        
            # Loads on Device
            subprocess.run(
                [sys.executable, loader, '--n6-loader-config', './config_n6l.json'],
                check=True
            )

            # Validates on Device
            exec_string = f'{stedgeai_exe} validate --c-api st-ai --model {model_path} --target stm32n6 ' +\
                        f'--mode target -d serial:921600 ' + _validate_data_args(batch_size) +\
                        input_type_flag +\
                        output_type_flag +\
                        f'--inputs-ch-position {input_chpos} ' +\
                        f'--outputs-ch-position {output_chpos} '
            args = shlex.split(exec_string, posix="win" not in sys.platform)
            subprocess.run(args, check=True)

        elif evaluation_target.lower()=="stedgeai_h7p":
            print("stedgeai_h7p validation")
            stedgeai_path = os.path.realpath(cfg.tools.stedgeai.path_to_stedgeai)
            root_path = os.path.dirname(os.path.dirname(os.path.dirname(stedgeai_path)))
            os_dir = _get_os_dir()
            loader_path = os.path.join(root_path, 'Utilities', 'scripts', 'N6_scripts', 'h7p_loader.py').replace("\\", '/')
            neural_art_json = os.path.join(
                root_path,
                'Utilities',
                os_dir,
                'targets',
                'stm32',
                'resources',
                'NPU',
                'STM32H7xx',
                'neural_art.json'
            ).replace("\\", '/')
            stedgeai_exe = f'{stedgeai_path}'
            loader = f'{loader_path}'
            os.chdir(os.path.dirname(loader))
            # Generates of model to be flashed on the stm32h7p device
            exec_string = f'{stedgeai_exe} generate --c-api st-ai --model {model_path} --target stm32h7 ' +\
                        f'--st-neural-art {profile}@{neural_art_json} ' +\
                        input_type_flag +\
                        output_type_flag +\
                        f'--inputs-ch-position {input_chpos} ' +\
                        f'--outputs-ch-position {output_chpos} '
            args = shlex.split(exec_string, posix="win" not in sys.platform)
            subprocess.run(args, check=True)
        
            # Loads on Device
            subprocess.run(
                [sys.executable, loader, '--loader-config', './config_h7p.json'],
                check=True
            )

            # Validates on Device
            print("Validation on fake data started")
            exec_string = f'{stedgeai_exe} validate --c-api st-ai --model {model_path} --target stm32h7 ' +\
                        f'--mode target -d serial:921600 ' + _validate_data_args(batch_size) +\
                        input_type_flag +\
                        output_type_flag +\
                        f'--inputs-ch-position {input_chpos} ' +\
                        f'--outputs-ch-position {output_chpos} '
            args = shlex.split(exec_string, posix="win" not in sys.platform)
            subprocess.run(args, check=True)
            print("Validation on fake data completed")
            
        elif evaluation_target.lower()=="stedgeai_host":
            print("stedgeai_host validation")
            stedgeai_path = os.path.realpath(cfg.tools.stedgeai.path_to_stedgeai)
            stedgeai_exe = f'{stedgeai_path}'
            # Generates dll for emulated embedded C code execution
            exec_string = f'{stedgeai_exe} generate --c-api st-ai --model {model_path} ' +\
                        f'--target stm32 ' +\
                        f'--dll ' +\
                        input_type_flag +\
                        output_type_flag +\
                        f'--inputs-ch-position {input_chpos} ' +\
                        f'--outputs-ch-position {output_chpos} '
            args = shlex.split(exec_string, posix="win" not in sys.platform)
            subprocess.run(args, check=True)
        
        elif evaluation_target.lower()=="host":
            print("host validation")

        else:
            raise ValueError(f"\nUnsupported evaluation target.")