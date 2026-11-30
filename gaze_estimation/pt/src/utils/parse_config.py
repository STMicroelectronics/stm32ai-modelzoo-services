#  /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
import math
from numbers import Real
from pathlib import Path

from hydra.core.hydra_config import HydraConfig
from common.utils import aspect_ratio_dict, check_attributes, postprocess_config_dict, check_config_attributes, \
                      parse_tools_section, parse_benchmarking_section, parse_mlflow_section, parse_quantization_section, \
                      parse_general_section, parse_top_level, parse_training_section, parse_prediction_section, parse_model_section, \
                      parse_deployment_section, check_hardware_type, parse_evaluation_section, \
                      check_model_file_extension, set_full_dataset_name
from omegaconf import OmegaConf, DictConfig
from munch import DefaultMunch
from typing import Dict


def parse_dataset_section(cfg: DictConfig, mode: str = None, mode_groups: DictConfig = None, hardware_type: str = None) -> None:
    """
    This function checks the preprocessing section of the config file.

    Args
        cfg (DictConfig): The dataset configuration parameters as a DefaultMunch dictionary.
        mode (str): the operation mode for example: 'quantization', 'evaluation', 'chain_tqe'...
        mode_groups (dict): the operation mode group. Each mode, including chained mode belongs to one or more
        mode_groups like 'quantization', 'evaluation'...which induces some specific requirements on dataset availability.

    Returns:
        None
    """
    legal_pt = ["dataset_name", "data_dir", "train_split", "val_split", "test_split", "data_download",
                "reference_path", "workers", "worker_seeding", "pin_mem", "prediction_path",
                "use_multi_epochs_loader", "quantization_path", "quantization_split",
                "quantization_max_samples", "seed", "use_head_pose", "dataset_subsetname"]
    legal = legal_pt
    required = []
    one_or_more = []
    if mode in mode_groups.training:
        required += ["data_dir"]
    elif mode in mode_groups.evaluation:
        required += ["data_dir", "test_split"]
        evaluation_root = cfg.data_dir
        # Check that the directory that contains the prediction tests files exist
        if not evaluation_root or not os.path.isdir(evaluation_root):
            raise FileNotFoundError("\nUnable to find the ETH-XGaze evaluation root directory\n"
                                    f"Received path: {evaluation_root}\nCheck dataset.data_dir.")
        if cfg.test_split in ("test", "test_person_specific") and (
            not cfg.reference_path or not os.path.isdir(cfg.reference_path)
        ):
            raise FileNotFoundError("\nUnable to find the directory evaluation_test_set_person_specific_setting/ref/reference_specific\n"
                                    "or evaluation_test_set_within_dataset_setting/ref/reference_within/ containing the labels for evaluation\n"
                                    f"Received path: {cfg.reference_path}\nPlease check the "
                                    "'dataset.reference_path' attribute in your configuration file. It should point to the official ETH-XGaze repository.")
        if cfg.test_split in ("test", "test_person_specific"):
            # HDF5 images and released TXT ground truth have separate roots.
            required += ["reference_path"]
        if cfg.test_split not in ("test", "test_person_specific", "val"):
            raise ValueError(
                "For ETH-XGaze evaluation, dataset.test_split must be 'test', 'test_person_specific', or labeled 'val'."
            )
    if mode in ["prediction"]:
        required += ["prediction_path",]
        # Check that the directory that contains the prediction tests files exist
        if not os.path.isdir(cfg.prediction_path):
            raise FileNotFoundError("\nUnable to find the directory containing the test files to predict\n"
                                    f"Received path: {cfg.prediction_path}\nPlease check the "
                                    "'dataset.prediction_path' attribute in your configuration file.")
    check_config_attributes(cfg, specs={"legal": legal, "all": required, "one_or_more": one_or_more},
                            section="dataset")

    # setting default values for the data_download and data_dir attributes to download data automatically if not provided
    if not cfg.data_download:
        cfg.data_download = False #True
    if cfg.data_download:
        if not cfg.data_dir:
            cfg.data_dir = './datasets/'


    if not cfg.validation_split:
        cfg.validation_split = 0.2
    cfg.check_image_files = cfg.check_image_files if cfg.check_image_files is not None else False
    cfg.seed = cfg.seed if cfg.seed is not None else 123
    if isinstance(cfg.seed, bool) or not isinstance(cfg.seed, int) or cfg.seed < 0:
        raise ValueError("dataset.seed must be a nonnegative integer")
    if cfg.quantization_max_samples is not None and (
        isinstance(cfg.quantization_max_samples, bool)
        or not isinstance(cfg.quantization_max_samples, int)
        or cfg.quantization_max_samples < 1
    ):
        raise ValueError("dataset.quantization_max_samples must be a positive integer")
    if mode in mode_groups.quantization and cfg.quantization_path and not os.path.isdir(cfg.quantization_path):
        raise FileNotFoundError(f"Calibration dataset.quantization_path not found: {cfg.quantization_path}")

    # Check the value of validation_split if it is set
    if cfg.validation_split:
        split = cfg.validation_split
        if split <= 0.0 or split >= 1.0:
            raise ValueError(f"\nThe value of `validation_split` should be > 0 and < 1. Received {split}\n"
                                "Please check the 'dataset' section of your configuration file.")

    # Check the value of quantization_split if it is set
    if cfg.quantization_split is not None:
        split = cfg.quantization_split
        if isinstance(split, bool) or not isinstance(split, Real) or not math.isfinite(split) or split <= 0.0 or split > 1.0:
            raise ValueError(f"\nThe value of `quantization_split` should be > 0 and <= 1. Received {split}\n"
                             "Please check the 'dataset' section of your configuration file.")


def parse_preprocessing_section(cfg: DictConfig, mode: str = None) -> None:
    """
    This function checks the preprocessing section of the config file.

    Args:
        cfg (DictConfig): The entire configuration file as a DefaultMunch dictionary.
        mode (str): the operation mode for example: 'quantization', 'evaluation'...

    Returns:
        None
    """

    legal = ["rescaling", "resizing", "color_mode", "normalization", "mean", "std"]
    if mode == 'deployment':
        # removing the obligation to have rescaling for the 'deployment' mode
        required = ["resizing", "color_mode"]
        check_config_attributes(cfg, specs={"legal": legal, "all": required}, section="preprocessing")
    else:
        required = ["rescaling", "resizing", "color_mode"]
        check_config_attributes(cfg, specs={"legal": legal, "all": required}, section="preprocessing")
        legal = ["scale", "offset"]
        check_config_attributes(cfg.rescaling, specs={"legal": legal, "all": legal}, section="preprocessing.rescaling")
        if cfg.normalization:
            legal = ["mean", "std"]
            check_config_attributes(cfg.normalization, specs={"legal": legal, "all": legal}, section="preprocessing.normalization")

    legal = ["interpolation", "aspect_ratio"]
    if cfg.resizing.aspect_ratio == "fit":
        required = ["interpolation", "aspect_ratio"]
    else:
        required = ["aspect_ratio"]

    check_config_attributes(cfg.resizing, specs={"legal": legal, "all": required}, section="preprocessing.resizing")

    # Check the of aspect ratio value
    aspect_ratio = cfg.resizing.aspect_ratio
    if aspect_ratio not in aspect_ratio_dict:
        raise ValueError(f"\nUnknown or unsupported value for `aspect_ratio` attribute. Received {aspect_ratio}\n"
                         f"Supported values: {list(aspect_ratio_dict.keys())}.\n"
                         "Please check the 'preprocessing.resizing' section of your configuration file.")

    if aspect_ratio == "fit":
        # Check resizing interpolation value
        check_config_attributes(cfg.resizing, specs={"all": ["interpolation"]}, section="preprocessing.resizing")
        interpolation_methods = ["bilinear", "nearest", "area", "lanczos3", "lanczos5", "bicubic", "gaussian",
                                 "mitchellcubic", "random"]
        if cfg.resizing.interpolation not in interpolation_methods:
            raise ValueError(f"\nUnknown value for `interpolation` attribute. Received {cfg.resizing.interpolation}\n"
                             f"Supported values: {interpolation_methods}\n"
                             "Please check the 'preprocessing.resizing' section of your configuration file.")

    # Check color mode value
    color_modes = ["grayscale", "rgb", "rgba"]
    if cfg.color_mode not in color_modes:
        raise ValueError(f"\nUnknown value for `color_mode` attribute. Received {cfg.color_mode}\n"
                         f"Supported values: {color_modes}\n"
                         "Please check the 'preprocessing' section of your configuration file.")


def parse_data_augmentation_section(cfg: DictConfig, config_dict: Dict) -> None:
    """
    This function checks the data augmentation section of the config file.
    The attribute that introduces the section is either `data_augmentation`
    or `custom_data_augmentation`. If it is `custom_data_augmentation`,
    the name of the data augmentation function that is provided must be
    different from `data_augmentation` as this is a reserved name.

    Args:
        cfg (DictConfig): The entire configuration file as a DefaultMunch dictionary.
        config_dict (Dict): The entire configuration file as a regular Python dictionary.

    Returns:
        None
    """

    if cfg.data_augmentation and cfg.custom_data_augmentation:
        raise ValueError("\nThe `data_augmentation` and `custom_data_augmentation` attributes "
                         "are mutually exclusive.\nPlease check your configuration file.")

    if cfg.data_augmentation:
        augmentation = config_dict["data_augmentation"].copy()
        if augmentation.get("augmentation_mode") == "deployment":
            from gaze_estimation.pt.src.datasets.augmentations import GazeDegradationConfig

            legal = ["augmentation_mode", "shared_hflip_probability", "degradation"]
            check_config_attributes(DefaultMunch.fromDict(augmentation), specs={"legal": legal, "all": ["degradation"]},
                                    section="data_augmentation")
            flip = augmentation.setdefault("shared_hflip_probability", 0.5)
            if isinstance(flip, bool) or not isinstance(flip, Real) or not math.isfinite(flip) or not 0 <= flip <= 1:
                raise ValueError("data_augmentation.shared_hflip_probability must be between 0 and 1")
            shape = cfg.model.input_shape[-3:]
            if shape[0] != 3 or shape[1] != shape[2]:
                raise ValueError("Deployment augmentation requires square RGB CHW input_shape")
            settings = dict(augmentation["degradation"])
            if "gaze_input_size" in settings and settings["gaze_input_size"] != shape[-1]:
                raise ValueError("degradation.gaze_input_size must match model.input_shape")
            settings["gaze_input_size"] = shape[-1]
            try:
                GazeDegradationConfig(**settings)
            except TypeError as error:
                raise ValueError(f"Invalid data_augmentation.degradation settings: {error}") from error
        cfg.data_augmentation = DefaultMunch.fromDict({})
        # The name of the Model Zoo data augmentation function is 'data_augmentation'.
        cfg.data_augmentation.function_name = "data_augmentation"
        cfg.data_augmentation.config = augmentation

    if cfg.custom_data_augmentation:
        check_attributes(cfg.custom_data_augmentation,
                         expected=["function_name"],
                         optional=["config"],
                         section="custom_data_augmentation")
        cfg.data_augmentation = DefaultMunch.fromDict({})
        if cfg.custom_data_augmentation["function_name"] == "data_augmentation":
            raise ValueError("\nThe function name `data_augmentation` is reserved.\n"
                             "Please use another name (attribute `function_name` in "
                             "the 'custom_data_augmentation' section).")
        cfg.data_augmentation.function_name = cfg.custom_data_augmentation.function_name
        if cfg.custom_data_augmentation.config:
            cfg.data_augmentation.config = config_dict['custom_data_augmentation']['config'].copy()
        del cfg.custom_data_augmentation


def parse_gaze_training_section(cfg):
    """Deployment optimizer/loss settings without teacher or KD configuration."""
    training = cfg.training
    defaults = {"lambda_geo": 1.0, "lambda_smooth": 0.1, "smooth_beta": 0.1,
                "grad_clip_norm": 1.0, "early_stopping_patience": 8, "freeze_bn_stats": False,
                "model_ema": False, "amp": False, "amp_impl": "native", "amp_dtype": "float16"}
    for name, value in defaults.items():
        if training[name] is None:
            training[name] = value
    for name in ("lambda_geo", "lambda_smooth", "grad_clip_norm"):
        value = training[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"training.{name} must be finite and nonnegative")
    if training.lambda_geo + training.lambda_smooth == 0:
        raise ValueError("At least one ground-truth loss weight must be positive")
    if not isinstance(training.smooth_beta, Real) or isinstance(training.smooth_beta, bool) or not math.isfinite(training.smooth_beta) or training.smooth_beta <= 0:
        raise ValueError("training.smooth_beta must be positive")
    for name in ("epochs", "batch_size", "early_stopping_patience"):
        value = training[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"training.{name} must be a positive integer")
    if training.model_ema:
        raise ValueError("Deployment training does not use EMA")
    if training.amp_impl != "native" or training.amp_dtype != "float16":
        raise ValueError("Deployment training uses native float16 torch.amp")
    if training.recovery_interval:
        raise ValueError("Use epoch-level last.pth resume; recovery_interval must be 0")
    optimizer = training.optimizer
    if not optimizer or (optimizer.opt or "adamw").lower() != "adamw":
        raise ValueError("Gaze deployment training uses optimizer.opt: adamw")
    optimizer.opt = "adamw"
    if optimizer.lr is None:
        optimizer.lr = (training.lr_scheduler.lr or training.lr_scheduler.lr_base or 1e-4) if training.lr_scheduler else 1e-4
    if optimizer.weight_decay is None:
        optimizer.weight_decay = 1e-4
    for name in ("lr", "weight_decay"):
        value = optimizer[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < (0 if name == "weight_decay" else 1e-30):
            raise ValueError(f"training.optimizer.{name} must be a valid nonnegative value (lr > 0)")
    if training.lr_scheduler is None:
        training.lr_scheduler = DefaultMunch.fromDict({})
    schedule = training.lr_scheduler
    if schedule.sched and schedule.sched.lower() not in ("cosine", "cosineannealinglr"):
        raise ValueError("Gaze training uses lr_scheduler.sched: cosine")
    schedule.sched = "cosine"
    if schedule.T_max is None:
        schedule.T_max = training.epochs
    if isinstance(schedule.T_max, bool) or not isinstance(schedule.T_max, int) or schedule.T_max < 1:
        raise ValueError("training.lr_scheduler.T_max must be a positive integer")
    schedule.eta_min = schedule.eta_min if schedule.eta_min is not None else 0.0
    if not isinstance(schedule.eta_min, Real) or not 0 <= schedule.eta_min <= optimizer.lr:
        raise ValueError("training.lr_scheduler.eta_min must be between 0 and lr")
    if training.resume_training_from and not os.path.isfile(training.resume_training_from):
        raise FileNotFoundError(f"Resume checkpoint not found: {training.resume_training_from}")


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
        "training": ["training", "chain_tqeb", "chain_tqe"],
        "evaluation": ["evaluation", "chain_tqeb", "chain_tqe", "chain_eqe", "chain_eqeb"],
        "quantization": ["quantization", "chain_tqeb", "chain_tqe", "chain_eqe",
                         "chain_qb", "chain_eqeb", "chain_qd"],
        "benchmarking": ["benchmarking", "chain_tqeb", "chain_qb", "chain_eqeb"],
        "deployment": ["deployment", "chain_qd"],
        "compression": []
    })

    mode_choices = ["training", "evaluation", "prediction", "deployment", "quantization", "benchmarking", "chain_tqeb",
                    "chain_tqe", "chain_eqe", "chain_qb", "chain_eqeb", "chain_qd"]
    legal = ["general", "operation_mode", "model", "dataset", "preprocessing", "data_augmentation", "custom_data_augmentation",
             "training", "quantization", "quantization_parameters", "quantization_extra_options", "mixed_quantization_algo",
             "evaluation", "prediction", "tools", "benchmarking", "deployment", "mlflow", "hydra", "use_case", "output_dir"]

    cfg.use_case = "gaze_estimation"
    # Reject unsupported modes before unrelated dataset/evaluation requirements.
    if cfg.operation_mode in mode_groups.quantization and cfg.quantization:
        if cfg.quantization.operating_mode not in (None, "default"):
            raise ValueError(
                "Gaze estimation currently supports only quantization.operating_mode: default; "
                f"received {cfg.quantization.operating_mode!r}."
            )
        for field in ("created_dataset_path", "calib_dataset_search_parameters", "iterative_quant_parameters"):
            if cfg.quantization[field] is not None:
                raise ValueError(
                    f"quantization.{field} is not supported for gaze estimation; "
                    "only quantization.operating_mode: default is available."
                )
    parse_top_level(cfg,
                    mode_groups=mode_groups,
                    mode_choices=mode_choices,
                    legal=legal)
    print(f"[INFO] : Running `{cfg.operation_mode}` operation mode")

    # Model section parsing
    if cfg.model:
        legal = [
            "framework", "model_path", "model_name", "input_shape", "pretrained", "model_type",
            "pretrained_dataset_name", "model_precision", "dropout",
        ]
        parse_model_section(cfg.model, cfg.operation_mode, mode_groups, legal=legal, required=[])

    # General section parsing
    if not cfg.general:
        cfg.general = DefaultMunch.fromDict({"project_name": "<unnamed>"})
    if cfg.model.framework == "tf":
        legal = ["project_name", "logs_dir", "saved_models_dir", "deterministic_ops",
                 "display_figures", "global_seed", "gpu_memory_limit", "num_threads_tflite", "device"]
    elif cfg.model.framework == "torch":
        legal = ["project_name", "output", "seed", "gpu_memory_limit", "saved_models_dir", "display_figures"]

    required = []
    parse_general_section(cfg.general,
                          mode=cfg.operation_mode,
                          mode_groups=mode_groups,
                          legal=legal,
                          required=required,
                          output_dir=HydraConfig.get().runtime.output_dir)

    # Select hardware_type from yaml information
    check_hardware_type(cfg,
                        mode_groups)


    # Dataset section parsing
    if not cfg.dataset:
        cfg.dataset = DefaultMunch.fromDict({})
    parse_dataset_section(cfg.dataset,
                          mode=cfg.operation_mode,
                          mode_groups=mode_groups,
                          hardware_type=cfg.hardware_type)
    set_full_dataset_name(cfg)

    # Preprocessing section parsing
    parse_preprocessing_section(cfg.preprocessing, mode=cfg.operation_mode)

    # Training section parsing
    if cfg.operation_mode in mode_groups.training:
        if cfg.data_augmentation or cfg.custom_data_augmentation:
            parse_data_augmentation_section(cfg, config_dict)
        if cfg.model.framework == "tf":
            legal = ["batch_size", "resume_training","epochs", "optimizer", "dropout", "frozen_layers",
                 "callbacks", "dryrun", 'trainer_name']
        elif cfg.model.framework == "torch":
            legal = ["epochs", "batch_size", "validation_batch_size", "optimizer",
                     "lr_scheduler", "bn_momentum", "bn_eps", "sync_bn", "dist_bn",
                     "model_ema", "model_ema_force_cpu", "model_ema_decay",
                     "worker_seeding", "trainer_name", "log_wandb", "log_tb", "log_interval",
                     "recovery_interval", "checkpoint_hist", "save_images", "amp", "amp_dtype",
                     "amp_impl", "tta", "eval_metric", "no_ddp_bb", "synchronize_step", "resume_training_from",
                     "lambda_geo", "lambda_smooth", "smooth_beta", "grad_clip_norm", "early_stopping_patience",
                     "freeze_bn_stats", "dryrun"]

        cfg.training.trainer_name = "ge_trainer"
        parse_training_section(cfg.training,
                               legal=legal)
        parse_gaze_training_section(cfg)

    # Quantization section parsing
    if cfg.operation_mode in mode_groups.quantization:
        legal = ["quantizer", "quantization_type", "quantization_input_type", "quantization_output_type",
                 "export_dir", "granularity", "target_opset", "optimize", "operating_mode",
                 "onnx_quant_parameters", "onnx_extra_options", "iterative_quant_parameters", "created_dataset_path",
                 "calib_dataset_search_parameters"]
        parse_quantization_section(cfg.quantization,
                                   legal=legal)
        if cfg.quantization.quantizer.lower() != "onnx_quantizer":
            raise ValueError("Gaze estimation supports quantization.quantizer: onnx_quantizer only")
        if cfg.model.framework != 'torch' or cfg.quantization.quantization_type != 'PTQ':
            raise ValueError('Gaze quantization supports Torch-exported ONNX models and PTQ only')
        if cfg.dataset.train_split in ('test', 'test_person_specific'):
            raise ValueError('Official test splits must not be used for quantization calibration; use train')
        for field in ('quantization_input_type', 'quantization_output_type'):
            if cfg.quantization[field] not in (None, 'float32', 'float'):
                raise ValueError('Gaze QDQ models require float32 input/output tensors')
        if not 15 <= cfg.quantization.target_opset <= 21:
            raise ValueError("Gaze quantization.target_opset must be between 15 and 21")
        options = cfg.quantization.onnx_quant_parameters
        if options:
            for name in ("weightType", "activType"):
                if options[name] is not None and options[name] not in ("Int4", "UInt4", "Int8", "UInt8", "Int16", "UInt16"):
                    raise ValueError(f"Unsupported quantization.onnx_quant_parameters.{name}: {options[name]}")
            if options.calibrate_method not in (None, "MinMax", "Entropy", "Percentile"):
                raise ValueError("calibrate_method must be MinMax, Entropy, or Percentile")
            if options.calibrate_percentile is not None and (
                isinstance(options.calibrate_percentile, bool) or not isinstance(options.calibrate_percentile, Real)
                or not math.isfinite(options.calibrate_percentile) or not 0 < options.calibrate_percentile <= 100
            ):
                raise ValueError("calibrate_percentile must be in (0, 100]")

    # Evaluation section parsing
    if cfg.operation_mode in mode_groups.evaluation:
        if not "evaluation" in cfg:
            cfg.evaluation = DefaultMunch.fromDict({})
        legal = ["gen_npy_input", "gen_npy_output", "npy_in_name", "npy_out_name", "target",
                 "profile", "input_type", "output_type", "input_chpos", "output_chpos", "max_samples", "batch_size"]
        if cfg.evaluation.batch_size is not None and (
            isinstance(cfg.evaluation.batch_size, bool)
            or not isinstance(cfg.evaluation.batch_size, int)
            or cfg.evaluation.batch_size <= 0
        ):
            raise ValueError("evaluation.batch_size must be a positive integer")
        parse_evaluation_section(cfg.evaluation,
                                 legal=legal)
        if cfg.evaluation.target not in ("host", "stedgeai_host", "stedgeai_n6", "stedgeai_h7p"):
            raise ValueError(f"Unsupported gaze evaluation target: {cfg.evaluation.target}")
        if cfg.evaluation.input_chpos not in ("chfirst", "chlast"):
            raise ValueError("evaluation.input_chpos must be 'chfirst' or 'chlast'")
        if cfg.evaluation.max_samples is not None and (
            isinstance(cfg.evaluation.max_samples, bool)
            or not isinstance(cfg.evaluation.max_samples, int)
            or cfg.evaluation.max_samples <= 0
        ):
            raise ValueError("evaluation.max_samples must be a positive integer")

    # Prediction section parsing
    if cfg.operation_mode == "prediction":
        if not "prediction" in cfg:
            cfg.prediction = DefaultMunch.fromDict({})
        parse_prediction_section(cfg.prediction)

    # Tools section parsing
#    if cfg.operation_mode in (mode_groups.benchmarking + mode_groups.deployment) \
#        or cfg.operation_mode == "evaluation" \
#        or cfg.operation_mode == "prediction":
    if (
        cfg.operation_mode in (mode_groups.benchmarking + mode_groups.deployment)
        or (
            cfg.operation_mode in mode_groups.evaluation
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
        if not cfg.tools or not cfg.tools.stedgeai:
            if cfg.operation_mode == "prediction":
                target = cfg.prediction.target
            elif cfg.operation_mode in mode_groups.evaluation:
                target = cfg.evaluation.target
            else:
                target = cfg.operation_mode
            raise ValueError(
                "The `tools.stedgeai` section is required when running "
                f"{cfg.operation_mode} on target `{target}`. "
                "Set `tools.stedgeai.path_to_stedgeai` to the ST Edge AI executable."
            )
        if (
            (
                (cfg.operation_mode == "prediction" and cfg.prediction.target != "host")
                or (cfg.operation_mode in mode_groups.evaluation and cfg.evaluation.target != "host")
            )
            and cfg.tools.stedgeai.on_cloud
        ):
            raise ValueError(
                "ST Edge AI evaluation/prediction requires a local "
                "ST Edge AI installation. Set `tools.stedgeai.on_cloud` to false "
                "and provide `tools.stedgeai.path_to_stedgeai`."
            )
        # Evaluation-only chains use the same local-tool requirements as evaluation.
        tools_mode = cfg.operation_mode
        if cfg.operation_mode in mode_groups.evaluation and cfg.operation_mode not in mode_groups.benchmarking:
            tools_mode = "evaluation"
        parse_tools_section(cfg.tools,
                            tools_mode,
                            cfg.hardware_type)

        target = None
        if cfg.operation_mode == "prediction":
            target = cfg.prediction.target
        elif cfg.operation_mode in mode_groups.evaluation:
            target = cfg.evaluation.target
        if target in ("stedgeai_n6", "stedgeai_h7p"):
            loader_name = (
                "n6_loader.py"
                if target == "stedgeai_n6"
                else "h7p_loader.py"
            )
            stedgeai_path = Path(cfg.tools.stedgeai.path_to_stedgeai).resolve()
            loader_path = stedgeai_path.parents[1] / "scripts" / "N6_scripts" / loader_name
            if not loader_path.is_file():
                raise ValueError(
                    f"Could not find `{loader_name}` at `{loader_path}`. "
                    "Set `tools.stedgeai.path_to_stedgeai` to the executable inside "
                    "a complete ST Edge AI installation."
                )

    # For MPU, check if online benchmarking is activated
    if cfg.operation_mode in mode_groups.benchmarking:
        if cfg.hardware_type == "MPU":
            if cfg.operation_mode == "benchmarking" and not cfg.tools.stedgeai.on_cloud:
                print("Target selected for benchmark :", cfg.benchmarking.board)
                print("Offline benchmarking for MPU is not yet available please use online benchmarking")
                exit(1)

    # Benchmarking section parsing
    if cfg.operation_mode in mode_groups.benchmarking:
        parse_benchmarking_section(cfg.benchmarking)
        if cfg.hardware_type == "MPU":
            if not cfg.tools.stedgeai.on_cloud:
                print("Target selected for benchmark :", cfg.benchmarking.board)
                print("Offline benchmarking for MPU is not yet available please use online benchmarking")
                exit(1)

    # Deployment section parsing
    if cfg.operation_mode in mode_groups.deployment:
        if cfg.hardware_type == "MCU":
            legal = ["c_project_path", "IDE", "verbosity", "hardware_setup"]
            legal_hw = ["serie", "board", "stlink_serial_number"]
            # Append additional items if board is "NUCLEO-H743ZI2"
            if cfg.deployment.hardware_setup.board == "NUCLEO-H743ZI2":
                legal_hw += ["input", "output"]
            # Append additional items if board is "NUCLEO-N657X0-Q"
            if cfg.deployment.hardware_setup.board == "NUCLEO-N657X0-Q":
                legal_hw += ["output"]
        else:
            legal = ["c_project_path", "board_deploy_path", "verbosity", "hardware_setup"]
            legal_hw = ["serie", "board", "ip_address", "stlink_serial_number"]
            if cfg.preprocessing.color_mode != "rgb":
                raise ValueError("\n Color mode used is not supported for deployment on MPU target \n Please use RGB format")
            if cfg.preprocessing.resizing.aspect_ratio != "fit":
                raise ValueError("\n Aspect ratio used is not supported for deployment on MPU target \n Please use FIT aspect ratio")
        parse_deployment_section(cfg.deployment,
                                 legal=legal,
                                 legal_hw=legal_hw)

    # MLFlow section parsing
    parse_mlflow_section(cfg.mlflow)

    return cfg