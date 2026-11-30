# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import argparse
import hydra
import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import mlflow
from hydra.core.hydra_config import HydraConfig
import random
import sys
from timm import utils as timm_utils
from types import SimpleNamespace

import numpy as np
from omegaconf import DictConfig
import torch
from clearml import Task
from clearml.backend_config.defs import get_active_config_file
import warnings
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from api import get_model, get_dataloaders, get_trainer, get_quantizer, get_evaluator, get_predictor
from common.benchmarking import benchmark, cloud_connect
from common.evaluation import gen_load_val
from common.prediction import gen_load_val_predict
from common.utils import mlflow_ini, log_to_file, display_figures, get_random_seed
from time_series_classification.tsai_adapter.src.utils import get_config


def _process_mode(cfg: DictConfig) -> None:
    """
    Process the selected mode of operation.

    Args:
        cfg (DictConfig): The configuration object.

    Returns:
        None. Executes the selected service and logs artifacts/metrics.
    Raises:
        ValueError: If an invalid operation_mode is selected or if required datasets are missing.
    """
    mode = cfg.operation_mode
    model_path = getattr(cfg.model, "model_path", None)
    mlflow.log_param("model_path", model_path)
    # Logging the operation_mode in the output_dir/stm32ai_main.log file
    log_to_file(cfg.output_dir, f'operation_mode: {mode}')

    model = get_model(cfg)
    dataloaders = None if mode == "benchmarking" else get_dataloaders(cfg)

    if mode == "training":
        trainer = get_trainer(cfg=cfg, model=model, dataloaders=dataloaders)
        trainer.train()
        display_figures(cfg)
        print("[INFO] : Training complete.")
    elif mode == "benchmarking":
        credentials = None
        if cfg.tools and cfg.tools.stedgeai and cfg.tools.stedgeai.on_cloud:
            _, _, credentials = cloud_connect(stedgeai_core_version=cfg.tools.stedgeai.version)
        benchmark(cfg=cfg, model_path_to_benchmark=model.model_path, credentials=credentials)
    elif mode == "quantization":
        quantizer = get_quantizer(cfg=cfg, model=model, dataloaders=dataloaders)
        quantizer.quantize()
        print("[INFO] : Quantization complete.")
    elif mode == "evaluation":
        gen_load_val(cfg=cfg, model=model)
        os.chdir(os.path.dirname(os.path.realpath(__file__)))
        evaluator = get_evaluator(cfg=cfg, model=model, dataloaders=dataloaders)
        evaluator.evaluate()
        display_figures(cfg)
        print("[INFO] : Evaluation complete.")
    elif mode == "prediction":
        gen_load_val_predict(cfg=cfg, model=model)
        os.chdir(os.path.dirname(os.path.realpath(__file__)))
        predictor = get_predictor(cfg=cfg, model=model, dataloaders=dataloaders)
        predictor.predict()
        display_figures(cfg)
        print("[INFO] : Prediction complete.")
    elif mode == "chain_tb":
        chain_tb(cfg=cfg, model=model, dataloaders=dataloaders)
        print("[INFO] : chain_tb complete.")
    elif mode == "chain_tbqeb":
        chain_tbqeb(cfg=cfg, model=model, dataloaders=dataloaders)
        print("[INFO] : chain_tbqeb complete.")
    elif mode == "chain_tqe":
        chain_tqe(cfg=cfg, model=model, dataloaders=dataloaders)
        print("[INFO] : chain_tqe complete.")
    elif mode == "chain_eqe":
        chain_eqe(cfg=cfg, float_model=model, dataloaders=dataloaders)
        print("[INFO] : chain_eqe complete.")
    elif mode == "chain_qb":
        chain_qb(cfg=cfg, float_model=model, dataloaders=dataloaders)
        print("[INFO] : chain_qb complete.")
    elif mode == "chain_eqeb":
        chain_eqeb(cfg=cfg, float_model=model, dataloaders=dataloaders)
        print("[INFO] : chain_eqeb complete.")
    else:
        raise ValueError(f"Invalid operation mode: {mode}")

    # Record the whole hydra working directory to get all info
    mlflow.log_artifact(cfg.output_dir)
    if mode in ["benchmarking", "chain_tb", "chain_tbqeb", "chain_qb", "chain_eqeb"]:
        mlflow.log_param("stedgeai_core_version", cfg.tools.stedgeai.version)
        mlflow.log_param("target", cfg.benchmarking.board)
    
    # Logging the completion of the chain
    log_to_file(cfg.output_dir, f'operation finished: {mode}')

    # ClearML
    if get_active_config_file() is not None: 
        print(f"[INFO] : ClearML task connection")
        task = Task.current_task()
        task.connect(cfg)


def chain_tb(cfg: DictConfig = None, model=None, dataloaders: dict = None) -> None:
    """Run training followed by benchmarking.

    Args:
        cfg: Parsed runtime configuration.
        model: Pre-loaded model or model specification (``TsaiModelSpec`` /
            ``Learner``).
        dataloaders: Dataset dictionary returned by the dataset loader.

    Returns:
        None
    """

    print("[INFO] : Running chain_tb")
    credentials = None
    if cfg.tools and cfg.tools.stedgeai and cfg.tools.stedgeai.on_cloud:
        _, _, credentials = cloud_connect(stedgeai_core_version=cfg.tools.stedgeai.version)

    trainer = get_trainer(cfg=cfg, model=model, dataloaders=dataloaders)
    trained_model = trainer.train()
    print("[INFO] : Training complete.")
    display_figures(cfg)
    benchmark(cfg=cfg, model_path_to_benchmark=trained_model.model_path, credentials=credentials)


def chain_tbqeb(cfg: DictConfig = None, model=None, dataloaders: dict = None) -> None:
    """Run training, benchmarking, quantization, evaluation, and final benchmarking.

    Full pipeline: train float model → benchmark float model → quantize →
    evaluate quantized model → benchmark quantized model.

    Args:
        cfg: Parsed runtime configuration.
        model: Pre-loaded model or model specification.
        dataloaders: Dataset dictionary returned by the dataset loader.

    Returns:
        None
    """

    print("[INFO] : Running chain_tbqeb")
    credentials = None
    if cfg.tools and cfg.tools.stedgeai and cfg.tools.stedgeai.on_cloud:
        _, _, credentials = cloud_connect(stedgeai_core_version=cfg.tools.stedgeai.version)

    trainer = get_trainer(cfg=cfg, model=model, dataloaders=dataloaders)
    trained_model = trainer.train()
    print("[INFO] : Training complete.")
    display_figures(cfg)
    benchmark(cfg=cfg, model_path_to_benchmark=trained_model.model_path, credentials=credentials)

    quantizer = get_quantizer(cfg=cfg, model=trained_model, dataloaders=dataloaders)
    quantized_model = quantizer.quantize()
    print("[INFO] : Quantization complete.")

    evaluator = get_evaluator(cfg=cfg, model=quantized_model, dataloaders=dataloaders)
    evaluator.evaluate()
    display_figures(cfg)
    print("[INFO] : Evaluation complete.")
    benchmark(cfg=cfg, model_path_to_benchmark=quantized_model.model_path, credentials=credentials)


def chain_tqe(cfg: DictConfig = None, model=None, dataloaders: dict = None) -> None:
    """Run training, quantization, and evaluation.

    Pipeline: train float model → quantize → evaluate quantized model.

    Args:
        cfg: Parsed runtime configuration.
        model: Pre-loaded model or model specification.
        dataloaders: Dataset dictionary returned by the dataset loader.

    Returns:
        None
    """

    print("[INFO] : Running chain_tqe")
    trainer = get_trainer(cfg=cfg, model=model, dataloaders=dataloaders)
    trained_model = trainer.train()
    print("[INFO] : Training complete.")
    display_figures(cfg)

    quantizer = get_quantizer(cfg=cfg, model=trained_model, dataloaders=dataloaders)
    quantized_model = quantizer.quantize()
    print("[INFO] : Quantization complete.")

    evaluator = get_evaluator(cfg=cfg, model=quantized_model, dataloaders=dataloaders)
    evaluator.evaluate()
    display_figures(cfg)
    print("[INFO] : Evaluation complete.")


def chain_eqe(cfg: DictConfig = None, float_model=None, dataloaders: dict = None) -> None:
    """Run evaluation, quantization, and evaluation.

    Pipeline: evaluate float model → quantize → evaluate quantized model.

    Args:
        cfg: Parsed runtime configuration.
        float_model: Loaded float model.
        dataloaders: Dataset dictionary returned by the dataset loader.

    Returns:
        None
    """

    print("[INFO] : Running chain_eqe")
    evaluator = get_evaluator(cfg=cfg, model=float_model, dataloaders=dataloaders)
    evaluator.evaluate()
    display_figures(cfg)
    print("[INFO] : Evaluation complete.")

    quantizer = get_quantizer(cfg=cfg, model=float_model, dataloaders=dataloaders)
    quantized_model = quantizer.quantize()
    print("[INFO] : Quantization complete.")

    evaluator = get_evaluator(cfg=cfg, model=quantized_model, dataloaders=dataloaders)
    evaluator.evaluate()
    display_figures(cfg)
    print("[INFO] : Evaluation complete.")


def chain_qb(cfg: DictConfig = None, float_model=None, dataloaders: dict = None) -> None:
    """Run quantization followed by benchmarking.

    Pipeline: quantize float model → benchmark quantized model.

    Args:
        cfg: Parsed runtime configuration.
        float_model: Loaded float model.
        dataloaders: Dataset dictionary returned by the dataset loader.

    Returns:
        None
    """

    print("[INFO] : Running chain_qb")
    credentials = None
    if cfg.tools and cfg.tools.stedgeai and cfg.tools.stedgeai.on_cloud:
        _, _, credentials = cloud_connect(stedgeai_core_version=cfg.tools.stedgeai.version)

    quantizer = get_quantizer(cfg=cfg, model=float_model, dataloaders=dataloaders)
    quantized_model = quantizer.quantize()
    print("[INFO] : Quantization complete.")
    benchmark(cfg=cfg, model_path_to_benchmark=quantized_model.model_path, credentials=credentials)


def chain_eqeb(cfg: DictConfig = None, float_model=None, dataloaders: dict = None) -> None:
    """Run evaluation, quantization, evaluation, and benchmarking.

    Full pipeline: evaluate float model → quantize → evaluate quantized model →
    benchmark quantized model.

    Args:
        cfg: Parsed runtime configuration.
        float_model: Loaded float model.
        dataloaders: Dataset dictionary returned by the dataset loader.

    Returns:
        None
    """

    print("[INFO] : Running chain_eqeb")
    credentials = None
    if cfg.tools and cfg.tools.stedgeai and cfg.tools.stedgeai.on_cloud:
        _, _, credentials = cloud_connect(stedgeai_core_version=cfg.tools.stedgeai.version)

    evaluator = get_evaluator(cfg=cfg, model=float_model, dataloaders=dataloaders)
    evaluator.evaluate()
    display_figures(cfg)
    print("[INFO] : Evaluation complete.")

    quantizer = get_quantizer(cfg=cfg, model=float_model, dataloaders=dataloaders)
    quantized_model = quantizer.quantize()
    print("[INFO] : Quantization complete.")

    evaluator = get_evaluator(cfg=cfg, model=quantized_model, dataloaders=dataloaders)
    evaluator.evaluate()
    display_figures(cfg)
    print("[INFO] : Evaluation complete.")
    benchmark(cfg=cfg, model_path_to_benchmark=quantized_model.model_path, credentials=credentials)


def _torch_specific_initializations(cfg: DictConfig = None) -> None:
    """PyTorch-specific initializations.

    Args:
        cfg (DictConfig): Configuration object.
    """
    # Set random seed for reproducibility
    seed = get_random_seed(cfg)
    print(f'[INFO] : The random seed for this simulation is {seed}')
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # Enable deterministic operations when requested
    if cfg.general and cfg.general.deterministic_ops:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        print('[INFO] : Deterministic operations enabled (warn_only=True).')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    temp_args = SimpleNamespace(
        device=device,
    )
    timm_utils.init_distributed_device(temp_args)

    cfg.device = temp_args.device
    cfg.world_size = temp_args.world_size
    cfg.rank = temp_args.rank
    cfg.local_rank = temp_args.local_rank
    cfg.distributed = temp_args.distributed


def _fw_agnostic_initializations(cfg: DictConfig = None) -> DictConfig:
    """
    Framework-agnostic initializations.

    This function performs initializations that are independent of the specific deep learning framework being used.
    It includes parsing the configuration file, setting up MLFlow, and initializing ClearML if a valid configuration
    file is found.

    Args:
        cfg (DictConfig): Configuration object.

    Returns:
        DictConfig: Updated configuration object with initialized settings.
    """

    # Parse the configuration file and set the output directory
    cfg = get_config(cfg)
    cfg.output_dir = HydraConfig.get().run.dir

    # Initialize MLFlow
    mlflow_ini(cfg)

    # Check if there's a valid ClearML configuration file and initialize ClearML
    print(f"[INFO] : ClearML config check")
    if get_active_config_file() is not None:
        print(f"[INFO] : ClearML initialization and configuration")
        task = Task.init(project_name=cfg.general.project_name,
                 task_name='time_series_classification_modelzoo_task')
        task.connect_configuration(name=cfg.operation_mode, 
                                   configuration=cfg)
    
    return cfg


@hydra.main(version_base=None, config_path="", config_name="user_config")
def main(cfg: DictConfig) -> None:
    """
    Main entry point of the script.

    Args:
        cfg (DictConfig): Configuration dictionary.

    Returns:
        None
    """

    cfg = _fw_agnostic_initializations(cfg)
    _torch_specific_initializations(cfg)
    _process_mode(cfg=cfg)
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config-path', type=str, default='', help='Path to folder containing configuration file')
    parser.add_argument('--config-name', type=str, default='user_config', help='name of the configuration file')
    parser.add_argument('params', nargs='*', help='List of parameters to over-ride in config.yaml')
    args = parser.parse_args()
    main()
    # logged post-hoc so the evaluation validation exporter can identify each run by its config
    mlflow.log_param('config_path', args.config_path)
    mlflow.log_param('config_name', args.config_name)
    mlflow.end_run()