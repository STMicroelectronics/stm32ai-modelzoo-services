# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022-2023 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/
import os
import random
import shutil
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from omegaconf import DictConfig
from munch import DefaultMunch

from common.utils import log_to_file


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac"}


def _default_score_fn(result) -> float:
    # IC evaluators already return a plain number, nothing to extract
    return float(result)


def _list_candidate_images(root: Path) -> List[str]:
    return [
        str(f) for f in root.rglob("*")
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    ]

def _list_candidate_audio(root: Path) -> List[str]:
    return [
        str(f) for f in root.rglob("*")
        if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS
    ]


def _prepare_empty_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path)
        return
    for element in Path(path).iterdir():
        try:
            if element.is_file() or element.is_symlink():
                element.unlink()
            elif element.is_dir():
                shutil.rmtree(element)
        except Exception as e:
            print(f"[WARNING] Could not remove {element}: {e}")


def _copy_to_dataset(src_path: str, dataset_dir: str) -> str:
    file_name = os.path.basename(src_path)
    dest = os.path.join(dataset_dir, file_name)
    shutil.copy2(src_path, dest)
    return dest


def _evaluate_dataset(cfg: DictConfig, model: object, dataset_dir: str,
                       get_dataloaders, get_quantizer, get_evaluator,
                       score_fn: Callable, dataloaders: dict = None) -> float:
    
    cfg.dataset.quantization_path = dataset_dir
    cfg.dataset.quantization_split = 1.0
    
    dataloaders_quantization = get_dataloaders(cfg=cfg)
    dataloaders["quantization"] = dataloaders_quantization["quantization"]
    
    quantizer = get_quantizer(cfg=cfg, model=model, dataloaders=dataloaders)
    quantized_model = quantizer.quantize()
    evaluator = get_evaluator(cfg=cfg, model=quantized_model, dataloaders=dataloaders)
    return score_fn(evaluator.evaluate()) 


def _plot_history(metric_float_const, metric_history_nan, metric_full_history,
                   output_file: str, title: str) -> None:
    plt.figure(figsize=(15, 5))
    grid_spec = gridspec.GridSpec(1, 1)
    plt.subplot(grid_spec[0])
    plt.grid(True)
    plt.title(title)
    plt.plot(metric_float_const, '-c', label='float')
    plt.plot(metric_history_nan, 'go', label='kept images')
    plt.plot(metric_full_history, '--r', label='all trials')
    plt.legend()
    plt.savefig(output_file)


def _set_qmn(cfg: DictConfig, value: bool) -> None:
    if cfg.quantization.onnx_quant_parameters is None:
        cfg.quantization.onnx_quant_parameters = DefaultMunch(None, {'Qmn': value, 'AdaQuant': value})
    else:
        cfg.quantization.onnx_quant_parameters.Qmn = value
        cfg.quantization.onnx_quant_parameters.AdaQuant = value


def _get_qmn(cfg: DictConfig) -> bool:
    if cfg.quantization.onnx_quant_parameters is None:
        return False
    val = cfg.quantization.onnx_quant_parameters.Qmn
    return bool(val) if val is not None else False


def _get_adaquant(cfg: DictConfig) -> bool:
    if cfg.quantization.onnx_quant_parameters is None:
        return False
    val = cfg.quantization.onnx_quant_parameters.AdaQuant
    return bool(val) if val is not None else False


def quantization_dataset_search(cfg: DictConfig = None,
                                 model: object = None,
                                 dataloaders: dict = None,
                                 get_dataloaders: type = None,
                                 get_quantizer: type = None,
                                 get_evaluator: type = None,
                                 flex: bool = False,
                                 score_fn: Callable = _default_score_fn,
                                 metric: str = "Accuracy") -> None:
    """
    Greedy search for a quantization calibration dataset. Shared between IC and OD.

    flex=False: standard search, keep an image only on strict improvement.
    flex=True: permissive search (small degradation tolerated) with QMN/AdaQuant
    toggled every iteration.

    score_fn: turns evaluator.evaluate()'s result into a single float. IC's
    evaluator already returns a number, so the default (float(result)) works
    as-is. OD's evaluator returns a per-class dict, so OD should pass its own
    extraction function.
    metric: the metric used depending on the UC. May be accuracy for some classification, AP_0.5 for the Detection, ...

    """

    NB_ITERATIONS_INIT_MAX = 5
    NB_ITERATIONS_MAX = 50
    DELTA_METRIC_F_THRESH = 0.5
    DELTA_METRIC_MAX_10_THRESH = 0.1
    NB_DATA_MIN = 8
    PERMISSIVE_THRESH = 0.2 if flex else 0.0

    original_qmn                = _get_qmn(cfg)
    original_adaquant           = _get_adaquant(cfg)
    original_quantization_path  = cfg.dataset.quantization_path
    original_quantization_split = cfg.dataset.quantization_split
    original_operating_mode     = cfg.quantization.operating_mode

    # get_quantizer() reads operating_mode - force it to 'default' so candidate
    # evaluations don't try to re-enter this same search
    cfg.quantization.operating_mode = 'default'

    if flex:
        _set_qmn(cfg, True)
        print("[INFO] : QMN and AdaQuant forced to True for dataset construction entry point.")

    try: 
        full_quant_list = _list_candidate_images(Path(cfg.dataset.quantization_path))
    except:
        full_quant_list = _list_candidate_audio(Path(cfg.dataset.training_audio_path))

    if not full_quant_list:
        raise RuntimeError("No candidate inputs found for quantization dataset search.")
    
    quantization_search_dir = cfg.quantization.calib_dataset_search_parameters.created_dataset_path
    _prepare_empty_dir(quantization_search_dir)

    evaluator = get_evaluator(cfg=cfg, model=model, dataloaders=dataloaders)
    metric_float = score_fn(evaluator.evaluate()) 

    print(f"[INFO] : === Calibration dataset construction ({'flex' if flex else 'standard'}) ===")

    # find the best first image among a few random candidates
    ref_avg_metric = 0.0
    best_sample_path: Optional[str] = None
    metric_history = []
    metric_history_nan = []
    metric_full_history = []
    metric_float_const = []

    for it in range(NB_ITERATIONS_INIT_MAX):
        next_sample_image_path = random.choice(full_quant_list)
        full_quant_list.remove(next_sample_image_path)
        dest = _copy_to_dataset(next_sample_image_path, quantization_search_dir)

        curr_avg_metric = _evaluate_dataset(cfg, model, quantization_search_dir,
                                               get_dataloaders, get_quantizer, get_evaluator,
                                               score_fn, dataloaders)
        print(f"[INFO] Init trial {it}: score = {curr_avg_metric:.4f} (best so far = {ref_avg_metric:.4f})")

        os.remove(dest)
        if curr_avg_metric > ref_avg_metric:
            ref_avg_metric = curr_avg_metric
            best_sample_path = next_sample_image_path

    if best_sample_path is None:
        cfg.quantization.operating_mode = original_operating_mode
        print("[WARNING] : No initial image found, check the source dataset.")
        return

    best_dest = _copy_to_dataset(best_sample_path, quantization_search_dir)
    print(f"[INFO] : Best initial image: {os.path.basename(best_dest)} ({metric}={ref_avg_metric:.3f})")

    metric_history.append(ref_avg_metric)
    metric_history_nan.append(ref_avg_metric)
    metric_full_history.append(ref_avg_metric)
    metric_float_const.append(metric_float)

    # main loop: add images one at a time, keep them if they help
    nb_images_in_dataset = 1
    qmn_state = False
    for it in range(NB_ITERATIONS_MAX):
        if flex:
            _set_qmn(cfg, qmn_state)
            qmn_state = not qmn_state
            print(f"[INFO] : iteration {it} | dataset={nb_images_in_dataset} images | QMN={_get_qmn(cfg)}")
        else:
            print(f"[INFO] : iteration {it} | dataset={nb_images_in_dataset} images")

        next_sample_image_path = random.choice(full_quant_list)
        full_quant_list.remove(next_sample_image_path)
        dest = _copy_to_dataset(next_sample_image_path, quantization_search_dir)

        curr_avg_metric = _evaluate_dataset(cfg, model, quantization_search_dir,
                                               get_dataloaders, get_quantizer, get_evaluator,
                                               score_fn, dataloaders)

        metric_full_history.append(curr_avg_metric)
        metric_float_const.append(metric_float)

        if curr_avg_metric >= ref_avg_metric:
            ref_avg_metric = curr_avg_metric
            nb_images_in_dataset += 1
            metric_history.append(ref_avg_metric)
            metric_history_nan.append(ref_avg_metric)
            print(f"[INFO] : Image kept (improvement) -- {metric}={curr_avg_metric:.3f}")
        elif (ref_avg_metric - curr_avg_metric) < PERMISSIVE_THRESH:
            nb_images_in_dataset += 1
            metric_history_nan.append(curr_avg_metric)
            print(f"[INFO] : Image kept (permissive, delta={ref_avg_metric - curr_avg_metric:.3f}) "
                  f"-- {metric}={curr_avg_metric:.3f}")
        else:
            metric_history_nan.append(np.nan)
            os.remove(dest)
            print(f"[INFO] : Image discarded (delta={ref_avg_metric - curr_avg_metric:.3f} > {PERMISSIVE_THRESH})")

        delta_metric_f = metric_float - ref_avg_metric
        if it > 10:
            avg_metric_last_10 = np.mean(metric_full_history[-10:])
            max_metric_last_10 = np.max(metric_full_history[-10:])
            delta_metric_max_10 = max_metric_last_10 - avg_metric_last_10
            if (delta_metric_f < DELTA_METRIC_F_THRESH or delta_metric_max_10 < DELTA_METRIC_MAX_10_THRESH) \
                    and (len(metric_history) >= NB_DATA_MIN):
                print(f"[INFO] : Quantization search early stopped at iteration {it}")
                break

    _set_qmn(cfg, original_qmn)
    if cfg.quantization.onnx_quant_parameters is not None:
        cfg.quantization.onnx_quant_parameters.AdaQuant = original_adaquant
    cfg.dataset.quantization_path  = original_quantization_path
    cfg.dataset.quantization_split = original_quantization_split
    cfg.quantization.operating_mode = original_operating_mode

    final_images = [f for f in Path(quantization_search_dir).iterdir()
                     if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]
    method_label = "Flex" if flex else "Standard"

    print(f"\n[INFO] : Calibration dataset final size: {len(final_images)} images")
    print(f"[INFO] : Final {metric} after quantization with optimized dataset ({method_label}): {ref_avg_metric:.3f} (%)")
    log_to_file(cfg.output_dir, f'Final {metric} after quantization with optimized dataset ({method_label}): {ref_avg_metric:.3f} (%)')
    log_to_file(cfg.output_dir, f'{metric} history: {metric_history}')
    log_to_file(cfg.output_dir, f'Calibration dataset final size: {len(final_images)} images')

    metrics_history_file = os.path.join(quantization_search_dir, "metrics_history.png")
    _plot_history(metric_float_const, metric_history_nan, metric_full_history,
                  metrics_history_file, title=f'{metric} history -- {method_label}')
    print(f'[INFO] : {method_label} quantization dataset extraction complete.')