#  /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
from pathlib import Path
import zipfile
from hydra.core.hydra_config import HydraConfig
from common.utils import postprocess_config_dict, check_config_attributes, parse_tools_section, parse_benchmarking_section, \
                         parse_mlflow_section, parse_top_level, parse_general_section, parse_training_section, \
                         parse_quantization_section, parse_evaluation_section, parse_prediction_section, \
                         check_hardware_type, parse_model_section, set_full_dataset_name
from omegaconf import OmegaConf, DictConfig
from munch import DefaultMunch


def _parse_dataset_section(cfg: DictConfig, mode: str = None, mode_groups: DictConfig = None) -> None:
    '''
    Parse and validate the `dataset` section of the configuration.

    Args:
        cfg (DictConfig): Full configuration object.
        mode (str): Selected operation mode.
        mode_groups (DictConfig): Groups of operation modes (training/evaluation/etc.).
    '''

    legal = ["dataset_name", "dataset_subsetname", "class_names", "training_path", "validation_path", "quantization_path", "prediction_path",
             "validation_split", "test_path", "test_split", "quantization_split", "classes_file_path", "to_cache", "seed"]

    required = []
    one_or_more = []
    if mode in mode_groups.training:
        required += ["training_path", "class_names"]
    elif mode in mode_groups.evaluation:
        one_or_more += ["test_path", "validation_path"]
    elif mode in mode_groups.prediction:
        required += ["prediction_path", "class_names"]
        
    # if normalization is enabled in preprocessing, then training_path is required
    normalization_enabled = bool(hasattr(cfg, 'preprocessing') and hasattr(cfg.preprocessing, 'normalization')
                                  and cfg.preprocessing.normalization)
    if normalization_enabled:
        required += ["training_path"]

    cfg = cfg.dataset
    check_config_attributes(cfg, specs={"legal": legal,
                            "all": required, "one_or_more": one_or_more},
                            section="dataset")

    # Set default values of missing optional attributes
    if not cfg.dataset_name:
        cfg.dataset_name = "<unnamed>"

    # validation_split/test_split only matter for modes that actually train or split
    # data; zero them out otherwise to avoid wastefully carving splits out of the training set.
    if mode in mode_groups.training:
        if not cfg.validation_split:
            cfg.validation_split = 0.2
    else:
        cfg.validation_split = 0.0
    if mode in mode_groups.training or mode in mode_groups.evaluation:
        if not cfg.test_split:
            cfg.test_split = 0.2
    else:
        cfg.test_split = 0.0
    if not cfg.quantization_split:
        cfg.quantization_split = 1.0 if mode in mode_groups.quantization else 0.0
    elif mode not in mode_groups.quantization:
        cfg.quantization_split = 0.0
    cfg.seed = cfg.seed if cfg.seed else 123
  
    # Check if we have at least two classes and set num_classes
    if  cfg.class_names:    
        if isinstance(cfg.class_names, list) and len(cfg.class_names) > 1:
            cfg.num_classes = len(cfg.class_names)
        else:
            raise ValueError(f"\nYour dataset must have at least two classes. Received: {len(cfg.class_names)}\n"
                                "Please check the 'dataset.class_names' section of your configuration file.")
            
    # Check the value of validation_split if it is set
    if cfg.validation_split:
        split = cfg.validation_split
        if split <= 0.0 or split >= 1.0:
            raise ValueError(f"\nThe value of `validation_split` should be > 0 and < 1. Received {split}\n"
                                "Please check the 'dataset' section of your configuration file.")

    # Check the value of test_split if it is set
    if cfg.test_split:
        split = cfg.test_split
        if split <= 0.0 or split >= 1.0:
            raise ValueError(f"\nThe value of `test_split` should be > 0 and < 1. Received {split}\n"
                                "Please check the 'dataset' section of your configuration file.")

    # Check the value of quantization_split if it is set
    if cfg.quantization_split:
        split = cfg.quantization_split
        if split <= 0.0 or split > 1.0:
            raise ValueError(f"\nThe value of `quantization_split` should be > 0 and <= 1. Received {split}\n"
                                "Please check the 'dataset' section of your configuration file.")

    dataset_paths = []
    # Datasets used in a training
    if mode in mode_groups.training:
        dataset_paths += [(cfg.training_path, "training"),]
        if cfg.validation_path:
            dataset_paths += [(cfg.validation_path, "validation"),]
        if cfg.test_path:
            dataset_paths += [(cfg.test_path, "test"),]

    # Datasets used in an evaluation
    if mode in mode_groups.evaluation:
        if cfg.test_path:
            dataset_paths += [(cfg.test_path, "test"),]
        elif cfg.validation_path:
            dataset_paths += [(cfg.validation_path, "validation"),]
        else:
            dataset_paths += [(cfg.training_path, "training"),]

    # Datasets used in a quantization
    if mode in mode_groups.quantization:
        if cfg.quantization_path:
            dataset_paths += [(cfg.quantization_path, "quantization"),]
    
    # Dataset used in a prediction
    if mode in mode_groups.prediction:
        dataset_paths += [(cfg.prediction_path, "prediction"),]

    if normalization_enabled:
        dataset_paths += [(cfg.training_path, "training"),]

    # Quantization falls back to sampling the training set when no quantization set is given
    if mode in mode_groups.quantization and not cfg.quantization_path:
        dataset_paths += [(cfg.training_path, "training"),]

    # Deduplicate while preserving order (some modes add the same path from multiple branches)
    dataset_paths = list(dict.fromkeys(dataset_paths))

    # Check that the dataset root directories exist
    for path, name in dataset_paths:
        message = f"\nPlease check the 'dataset.{name}_path' attribute in your configuration file."
        print(f"[INFO] : Checking {name} dataset path: {path}")
        if path:
            folder = os.path.dirname(path)
            zip_path = folder + '.zip'
            if not (os.path.isfile(path) or os.path.isfile(zip_path)):
                raise FileNotFoundError(f"\nUnable to find the root directory of the {name} set\n"
                                        f"Received path: {path}{message}")
            elif os.path.isfile(zip_path):
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    files_in_zip = [f for f in zip_ref.namelist() if not f.endswith('/')]
                if os.path.relpath(path, folder) not in files_in_zip:
                    raise FileNotFoundError(f"\nUnable to find the root directory of the {name} set inside the ZIP file\n"
                                            f"Received path: {path} in ZIP: {zip_path}{message}")

    # Null out any path attribute not required by the current mode, so the loader
    # only reads the files that are actually needed.
    required_path_attrs = {
        "training": "training_path",
        "validation": "validation_path",
        "test": "test_path",
        "quantization": "quantization_path",
        "prediction": "prediction_path",
    }
    paths_to_keep = {required_path_attrs[name] for _, name in dataset_paths}
    for path_attr in required_path_attrs.values():
        if path_attr not in paths_to_keep:
            setattr(cfg, path_attr, None)


def _parse_preprocessing_section(cfg: DictConfig) -> None:
    '''
    Parse and validate the `preprocessing` section of the configuration.

    Args:
        cfg (DictConfig): Configuration dictionary containing the preprocessing info.
    '''

    legal = ["downsampling", "normalization", "time_domain"]
    check_config_attributes(cfg, specs={"legal": legal, "all": legal}, section="preprocessing")


def get_config(config_data: DictConfig) -> DefaultMunch:
    """
    Converts the configuration data, performs some checks and reformats
    some sections so that they are easier to use later on.

    Args:
        config_data (DictConfig): dictionary containing the entire configuration file.

    Returns:
        DefaultMunch: The configuration object.
    """

    config_dict = OmegaConf.to_container(config_data)

    # Restore booleans, numerical expressions and tuples
    # Expand environment variables
    postprocess_config_dict(config_dict)

    # Top level section parsing
    cfg = DefaultMunch.fromDict(config_dict)
    mode_groups = DefaultMunch.fromDict({
        "training": ["training", "chain_tb", "chain_tbqeb", "chain_tqe"],
        "evaluation": ["evaluation", "chain_tqe", "chain_eqe", "chain_eqeb"],
        "benchmarking": ["benchmarking", "chain_tbqeb", "chain_qb", "chain_eqeb", "chain_tb"],
        "quantization": ["quantization", "chain_tbqeb", "chain_tqe", "chain_eqe", "chain_qb", "chain_eqeb"],
        "deployment": [],
        "prediction": ["prediction"],
        "compression": []
    })
    mode_choices = [
        "training", "evaluation", "benchmarking", "chain_tb", "quantization",
        "chain_tbqeb", "chain_tqe", "chain_eqe", "chain_qb", "chain_eqeb", "prediction"]
    legal = ["general", "model", "operation_mode", "dataset", "preprocessing", "training",
             "evaluation", "prediction", "tools", "benchmarking", "mlflow", "quantization"]
    parse_top_level(cfg, 
                    mode_groups=mode_groups,
                    mode_choices=mode_choices,
                    legal=legal)
    print(f"[INFO] : Running `{cfg.operation_mode}` operation mode")
    cfg.use_case = "arc_fault_detection"

    # Model section parsing
    legal = ["framework", "model_name", "input_shape", "model_path", "pretrained", "pretrained_dataset_name",
             "model_precision", "arch_params"]
    required = []
    if cfg.model:
        parse_model_section(cfg.model, cfg.operation_mode, mode_groups, legal, required)
        mode = cfg.operation_mode
        model_precision = getattr(cfg.model, "model_precision", None)
        if mode in (mode_groups.training + mode_groups.quantization):
            if str(model_precision).lower() != "float32":
                cfg.model.model_precision = "float32"
        else:
            if model_precision is None:
                cfg.model.model_precision = "w8a8_ptq"
        set_full_dataset_name(cfg)

    # General section parsing
    if not cfg.general:
        cfg.general = DefaultMunch.fromDict({"project_name": "AFD"})
    legal = ["project_name", "model_path", "logs_dir", "saved_models_dir", "deterministic_ops",
            "display_figures", "global_seed", "gpu_memory_limit", "num_threads_tflite"]
    required = []
    parse_general_section(cfg.general, 
                          mode=cfg.operation_mode, 
                          mode_groups=mode_groups,
                          legal=legal,
                          required=required,
                          output_dir = HydraConfig.get().runtime.output_dir)

    # Select hardware_type from yaml information
    check_hardware_type(cfg, mode_groups)

    # Preprocessing section parsing (pure benchmarking never touches data)
    if cfg.operation_mode != "benchmarking":
        _parse_preprocessing_section(cfg.preprocessing)

    # Dataset section parsing
    if not cfg.dataset:
        cfg.dataset = DefaultMunch.fromDict({})
    if cfg.operation_mode != "benchmarking":
        _parse_dataset_section(cfg, mode=cfg.operation_mode, mode_groups=mode_groups)
    
    # Training section parsing
    if cfg.operation_mode in mode_groups.training:
        legal = ["model", "batch_size", "epochs", "optimizer",
                 "callbacks", "initialize_parameters_from"]
        parse_training_section(cfg.training, 
                               legal=legal)

    # Quantization section parsing
    if cfg.operation_mode in mode_groups.quantization:
        legal = ["quantizer", "quantization_type", "quantization_input_type", "quantization_output_type",
                 "export_dir", "granularity", "target_opset", "optimize", "operating_mode",
                 "onnx_quant_parameters", "onnx_extra_options", "iterative_quant_parameters"]
        parse_quantization_section(cfg.quantization,
                                   legal=legal)

    # Evaluation section parsing
    if cfg.operation_mode in mode_groups.evaluation:
        if not "evaluation" in cfg:
            cfg.evaluation = DefaultMunch.fromDict({})
        legal = ["gen_npy_input", "gen_npy_output", "npy_in_name", "npy_out_name", "target", 
                 "profile", "input_type", "output_type", "input_chpos", "output_chpos"]
        parse_evaluation_section(cfg.evaluation,
                                 legal=legal)

    # Prediction section parsing
    if cfg.operation_mode == "prediction":
        if not "prediction" in cfg:
            cfg.prediction = DefaultMunch.fromDict({})
        parse_prediction_section(cfg.prediction)

    # Tools section parsing
    if (
        cfg.operation_mode in (mode_groups.benchmarking + mode_groups.deployment)
        or (
            cfg.operation_mode == "evaluation"
            and "evaluation" in cfg
            and "target" in cfg.evaluation
            and cfg.evaluation.target != "host"
        )
        or (
            cfg.operation_mode == "prediction"
            and "prediction" in cfg
            and "target" in cfg.prediction
            and cfg.prediction.target != "host"
        )
    ):
        parse_tools_section(cfg.tools, 
                            cfg.operation_mode,
                            cfg.hardware_type)

    # Benchmarking section parsing
    if cfg.operation_mode in mode_groups.benchmarking:
        parse_benchmarking_section(cfg.benchmarking)
        if cfg.hardware_type == "MPU" :
            if not (cfg.tools.stm32ai.on_cloud):
                print("Target selected for benchmark :", cfg.benchmarking.board)
                print("Offline benchmarking for MPU is not yet available please use online benchmarking")
                exit(1)

    # MLFlow section parsing
    parse_mlflow_section(cfg.mlflow)
    return cfg
