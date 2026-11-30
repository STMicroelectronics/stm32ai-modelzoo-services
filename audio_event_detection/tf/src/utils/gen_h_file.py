#  /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022-2023 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import ssl

ssl._create_default_https_context = ssl._create_unverified_context
from datetime import datetime
import os
import numpy as np
import tensorflow as tf
from typing import Tuple, Dict, Optional
from hydra.core.hydra_config import HydraConfig


def _is_power_of_two(n):
    return (n != 0) and (n & (n - 1) == 0)


def is_h7p_target(config):
    '''Returns True if the deployment targets the STM32H7P5I-DK board'''
    hardware_setup = config.deployment.hardware_setup
    return hardware_setup.board == "STM32H7P5I-DK"


def _format_class_list(class_names, macro_prefix='#define AI_MODEL_CLASS_LIST    {', indent=50, max_width=72):
    '''Formats the class names as a (multi-line) C initializer, e.g. {"a","b",\\ "c"}'''
    lines = []
    cur = macro_prefix
    cur_width = len(macro_prefix)
    first_on_line = True
    for i, name in enumerate(class_names):
        token = '"{}"'.format(name) + (',' if i < len(class_names) - 1 else '}')
        if not first_on_line and cur_width + len(token) > max_width:
            lines.append(cur + '\\')
            cur = ' ' * indent
            # Width is measured from the start of the macro value on continuation lines
            cur_width = len(macro_prefix)
        cur += token
        cur_width += len(token)
        first_on_line = False
    lines.append(cur)
    return '\n'.join(lines)


def _write_h7p_header(file_path, config, class_names, mel_filt_len):
    '''
    Writes ai_model_config.h in the format expected by the STM32H7P Getting Started application.
    mel_filt_len is the length of the (sparse) mel filter weights LUT.
    '''
    if config.feature_extraction.norm is None or config.feature_extraction.norm == "None":
        normalize = 0
    elif config.feature_extraction.norm == "slaney":
        normalize = 1
    else:
        raise ValueError("feature_extraction.norm must either be None or 'slaney' for Getting Started")

    mel_formula = "MEL_HTK" if config.feature_extraction.htk else "MEL_SLANEY"

    if int(config.feature_extraction.power) == 1:
        spectrum_type = "SPECTRUM_TYPE_MAGNITUDE"
    elif int(config.feature_extraction.power) == 2:
        spectrum_type = "SPECTRUM_TYPE_POWER"
    else:
        raise ValueError(f"Higher powers than 2 for spectrogram not supported in Getting Started. \n \
                         Config file had feature_extraction.power = {config.feature_extraction.power}")

    log_formula = "LOGMELSPECTROGRAM_SCALE_DB" if config.feature_extraction.to_db else "LOGMELSPECTROGRAM_SCALE_LOG"

    with open(file_path, "wt") as f:
        f.write('/**\n')
        f.write(' ******************************************************************************\n')
        f.write(' * @file    ai_model_config.h\n')
        f.write(' * @author  STMicroelectronics - AIS - MCD Team\n')
        f.write(' * @version 1.0.0\n')
        f.write(f' * @date    {datetime.now().strftime("%Y-%b-%d")}\n')
        f.write(' * @brief   Configure the getting started functionality\n')
        f.write(' *\n')
        f.write(' * Each logic module of the application should define a DEBUG control byte\n')
        f.write(' * used to turn on/off the log for the module.\n')
        f.write(' *\n')
        f.write(' *********************************************************************************\n')
        f.write(' * @attention\n')
        f.write(' *\n')
        f.write(' * Copyright (c) 2026 STMicroelectronics\n')
        f.write(' * All rights reserved.\n')
        f.write(' *\n')
        f.write(' * This software is licensed under terms that can be found in the LICENSE file in\n')
        f.write(' * the root directory of this software component.\n')
        f.write(' * If no LICENSE file comes with this software, it is provided AS-IS.\n')
        f.write(' *********************************************************************************\n')
        f.write(' */\n')
        f.write('\n')
        f.write('/* Define to prevent recursive inclusion -------------------------------------*/\n')
        f.write('#ifndef AI_MODEL_CONFIG_H\n')
        f.write('#define AI_MODEL_CONFIG_H\n')
        f.write('\n')
        f.write('#ifdef __cplusplus\n')
        f.write('extern "C" {\n')
        f.write('#endif\n')
        f.write('\n')
        f.write('/* Exported constants --------------------------------------------------------*/\n')
        f.write('#define AI_MODEL_TRANSPOSE  (1U)\n')
        f.write('#define AI_MODEL_CLASS_NUMBER  ({}U)\n'.format(len(class_names)))
        f.write(_format_class_list(class_names) + '\n')
        f.write('#define AI_OOD_THR             ({}F)\n'.format(float(config.deployment.unknown_class_threshold)))
        f.write('#define AI_SPECT_NMEL          ({}U)\n'.format(config.feature_extraction.n_mels))
        f.write('#define AI_SPECT_COL           ({}U)\n'.format(config.feature_extraction.patch_length))
        f.write('#define AI_SPECT_HOP_LEN       ({}U)\n'.format(config.feature_extraction.hop_length))
        f.write('#define AI_SPECT_NFFT          ({}U)\n'.format(config.feature_extraction.n_fft))
        f.write('#define AI_SPECT_WIN_LEN       ({}U)\n'.format(config.feature_extraction.window_length))
        f.write('#define AI_SPECT_MEL_FILT_LEN  ({}U)\n'.format(mel_filt_len))
        f.write('#define AI_SPECT_NORMALIZE     ({}U)\n'.format(normalize))
        f.write('#define AI_SPECT_FORMULA       ({})\n'.format(mel_formula))
        f.write('#define AI_SPECT_FMIN          ({}U)\n'.format(config.feature_extraction.fmin))
        f.write('#define AI_SPECT_FMAX          ({}U)\n'.format(config.feature_extraction.fmax))
        f.write('#define AI_SPECT_TYPE          ({})\n'.format(spectrum_type))
        f.write('#define AI_SPECT_LOG_FORMULA   ({})\n'.format(log_formula))
        f.write('\n')
        f.write('#ifdef __cplusplus\n')
        f.write('}\n')
        f.write('#endif\n')
        f.write('\n')
        f.write('#endif /* AI_MODEL_CONFIG_H */\n')

def gen_h_user_file(config):
    '''
    Generates the ai_model_config.h header file for the Getting Started C application,
    and performs a few checks for incorrect parameter values.
    Writes directly to output_dir/C_header/ai_model_config.h
    
    Inputs
    ------
    config : dict, configuration dictionary

    Outputs
    -------
    None
    '''
    # Bunch of checks to see if parameters are valid
    assert config.preprocessing.target_rate in [16000, 48000], (
        "Target rate should match one of the available ODR rates of digital microphone, e.g. 16000 or 48000")
    if is_h7p_target(config):
        assert config.preprocessing.target_rate == 16000, (
            "The STM32H7P application acquires audio at 16000 Hz, preprocessing.target_rate must be 16000")
    assert _is_power_of_two(config.feature_extraction.n_fft), (
        "n_fft must be power of 2 due to ARM CMSIS-DSP implementation constraints"
    )
    assert config.feature_extraction.window_length <= config.feature_extraction.n_fft, (
        "Window length must be lower or equal to n_fft"
    )

    # Sort names from config as was done when training model
    class_names = config.dataset.class_names
    n_classes = len(class_names)
    if config.dataset.use_garbage_class:
        n_classes += 1
        class_names.append("other")
    class_names = sorted(class_names)

    classes = '{' + ','.join(['"' + x + '"' for x in class_names]) + '}'
    path = os.path.join(HydraConfig.get().runtime.output_dir, "C_header/")

    try:
        os.mkdir(path)
    except OSError as error:
        print(error)

    if is_h7p_target(config):
        # Imported here to avoid a circular import, lookup_tables_generator imports this module
        # we use this to get the mel filter LUT length to write to the H7P header file
        from .lookup_tables_generator import generate_mel_LUTs
        mel_filter_lut, _, _ = generate_mel_LUTs(
            sr=config.preprocessing.target_rate,
            n_fft=config.feature_extraction.n_fft,
            n_mels=config.feature_extraction.n_mels,
            fmax=config.feature_extraction.fmax,
            fmin=config.feature_extraction.fmin,
            norm=config.feature_extraction.norm,
            htk=config.feature_extraction.htk)
        _write_h7p_header(os.path.join(path, "ai_model_config.h"), config, class_names,
                          mel_filt_len=len(mel_filter_lut))
        return

    with open(os.path.join(path, "ai_model_config.h"), "wt") as f:
        f.write('/**')
        f.write('******************************************************************************\n')
        f.write('* @file    ai_model_config.h\n')
        f.write('* @author  STMicroelectronics - AIS - MCD Team\n')
        f.write('* @version 1.0.0\n')
        f.write(f'* @date    {datetime.now().strftime("%Y-%b-%d")}\n')
        f.write('* @brief   Configure the getting started functionality\n')
        f.write('*\n')
        f.write('*  Each logic module of the application should define a DEBUG control byte\n')
        f.write('* used to turn on/off the log for the module.\n')
        f.write('*\n')
        f.write('*********************************************************************************\n')
        f.write('* @attention\n')
        f.write('*\n')
        f.write('* Copyright (c) 2022 STMicroelectronics\n')
        f.write('* All rights reserved.\n')
        f.write('*\n')
        f.write('* This software is licensed under terms that can be found in the LICENSE file in\n')
        f.write('* the root directory of this software component.\n')
        f.write('* If no LICENSE file comes with this software, it is provided AS-IS.\n')
        f.write('*********************************************************************************\n')
        f.write('*/\n')

        f.write("/* ---------------    Generated code    ----------------- */\n")
        f.write('#ifndef AI_MODEL_CONFIG_H\n')
        f.write('#define AI_MODEL_CONFIG_H\n')
        f.write('\n')
        f.write('#ifdef __cplusplus\n')
        f.write('extern "C" {\n')
        f.write('#endif\n')
        f.write('\n')
        f.write('#define CTRL_X_CUBE_AI_MODEL_NAME                 "X-CUBE-AI AED"\n')
        f.write('#define CTRL_X_CUBE_AI_MODEL_NB_OUTPUT            (1U)\n')
        f.write('#define CTRL_X_CUBE_AI_MODEL_OUTPUT_1             (CTRL_AI_CLASS_DISTRIBUTION)\n')
        f.write('#define CTRL_X_CUBE_AI_MODEL_CLASS_NUMBER         ({}U)\n'.format(n_classes))
        f.write('#define CTRL_X_CUBE_AI_MODEL_CLASS_LIST           {}\n'.format(classes))
        f.write('#define CTRL_X_CUBE_AI_SENSOR_TYPE               COM_TYPE_MIC\n')
        f.write('#define CTRL_X_CUBE_AI_SENSOR_NAME               "imp34dt05"\n')
        # NOTE : Letting user choose mic ODR.
        f.write('#define CTRL_X_CUBE_AI_SENSOR_ODR                ({}.0F)\n'.format(config.preprocessing.target_rate))
        f.write('#define CTRL_X_CUBE_AI_SENSOR_FS                 (112.5F)\n')
        f.write('#define CTRL_X_CUBE_AI_NB_SAMPLES                (0U)\n')
        # NOTE : Update this when we support additional preprocessing types
        f.write('#define CTRL_X_CUBE_AI_PREPROC                   (CTRL_AI_SPECTROGRAM_LOG_MEL)\n')
        f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_NMEL          ({}U)\n'.format(config.feature_extraction.n_mels))
        f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_COL           ({}U)\n'.format(config.feature_extraction.patch_length))
        f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_HOP_LENGTH    ({}U)\n'.format(config.feature_extraction.hop_length))
        f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_NFFT          ({}U)\n'.format(config.feature_extraction.n_fft))
        f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_WINDOW_LENGTH ({}U)\n'.format(config.feature_extraction.window_length))
        if config.feature_extraction.norm is None or config.feature_extraction.norm == "None":
            f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_NORMALIZE     (0U) // (1U)\n')
        elif config.feature_extraction.norm == "slaney":
            f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_NORMALIZE     (1U) // (0U)\n')
        else:
            raise ValueError("feature_extraction.norm must either be None or 'slaney' for Getting Started")
        
        if config.feature_extraction.htk:
            f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_FORMULA       (MEL_HTK) //MEL_SLANEY\n')
        else:
            f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_FORMULA       (MEL_SLANEY) //MEL_HTK\n')
        f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_FMIN          ({}U)\n'.format(config.feature_extraction.fmin))
        f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_FMAX          ({}U)\n'.format(config.feature_extraction.fmax))
        if int(config.feature_extraction.power) == 1:
            f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_TYPE          (SPECTRUM_TYPE_MAGNITUDE) // ,  /*!< magnitude spectrum */\n')
        elif int(config.feature_extraction.power) == 2:
            f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_TYPE          (SPECTRUM_TYPE_POWER) // ,  /*!< squared magnitude spectrum */\n')
        else:
            raise ValueError(f"Higher powers than 2 for spectrogram not supported in Getting Started. \n \
                             Config file had feature_extraction.power = {config.feature_extraction.power}")
        if config.feature_extraction.to_db:
            f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_LOG_FORMULA   (LOGMELSPECTROGRAM_SCALE_DB) //LOGMELSPECTROGRAM_SCALE_LOG\n')
        else:
            f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_LOG_FORMULA   (LOGMELSPECTROGRAM_SCALE_LOG) //LOGMELSPECTROGRAM_SCALE_DB\n')
        # NOTE : Make this a deployment parameter
        # For now, just disable it if spec is db scale
        if config.feature_extraction.to_db:
            f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_SILENCE_THR   (0) // 0 means disabled\n')
        else:
            f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_SILENCE_THR   (100U) // 0 means disabled\n')
        f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_WIN           (user_win)\n')
        f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_MEL_LUT       (user_melFiltersLut)\n')
        f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_MEL_START_IDX (user_melFiltersStartIndices)\n')
        f.write('#define CTRL_X_CUBE_AI_SPECTROGRAM_MEL_STOP_IDX  (user_melFiltersStopIndices)\n')
        f.write('#define CTRL_X_CUBE_AI_OOD_THR                   ({}F)\n'.format(config.deployment.unknown_class_threshold))
        if config.deployment.hardware_setup.serie == "STM32U3" or config.deployment.hardware_setup.board == "NUCLEO-U3C5ZI-Q":
            f.write(('#define CTRL_X_CUBE_AI_MODEL_NO_TRANSPOSE (0) \n'))
        f.write('#define CTRL_SEQUENCE                            {CTRL_CMD_PARAM_AI,0}\n')
        f.write('\n')
        f.write('#ifdef __cplusplus\n')
        f.write('}\n')
        f.write('#endif\n')
        f.write('\n')
        f.write('#endif /* AI_MODEL_CONFIG_H */\n')
