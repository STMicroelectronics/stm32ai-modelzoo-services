#  /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2022-2023 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, DictConfig
from munch import DefaultMunch

from common.utils import (
    aspect_ratio_dict, postprocess_config_dict, check_config_attributes, parse_tools_section, 
    parse_benchmarking_section, parse_mlflow_section, parse_quantization_section, parse_general_section, 
    parse_top_level, parse_random_periodic_resizing, parse_training_section, parse_prediction_section,
    parse_deployment_section, check_hardware_type, parse_evaluation_section, get_class_names_from_file,
    parse_model_section, set_full_dataset_name)


def _check_dataset_paths_and_contents_pascal_voc(cfg, mode: str = None, mode_groups: DictConfig = None, extended_evaluation_group: bool = False) -> None:
    """
        This function checks that the paths available in the config file are valid, depending on the operation mode
        considered.
        It also checks if it is compatible with Pascal VOC structure
        args:
            cfg (DictConfig): dictionary containing the configuration file section to check
            mode (str): operation mode: 'quantization', 'training'...as well as chained operation modes: 'chain_tqe',
            'chain_eqe'...
            mode_groups (dictionary): each operation mode belongs to one or more mode_groups which induces some
            specific requirements on dataset availability
            extended_evaluation_group (bool): Flag indicating whether the extended evaluation group is required, typically for certain quantization modes
    """

    dataset_paths = {}

    train_images_paths_valid = True if (cfg.train_images_path and cfg.train_annotations_path and cfg.train_files_path) \
        else False
    val_images_paths_valid = True if (cfg.val_images_path and cfg.val_annotations_path and cfg.val_files_path) \
        else False
    quantization_paths_valid = True if cfg.quantization_path else False
    test_images_paths_valid = True if (cfg.test_images_path and cfg.test_annotations_path and cfg.test_files_path) else False

    # Datasets used in a training
    if mode in mode_groups.training:
        if train_images_paths_valid:
            dataset_paths["train_images_path"] = cfg.train_images_path
            dataset_paths["train_annotations_path"] = cfg.train_annotations_path
            dataset_paths["train_files_path"] = cfg.train_files_path
        else:
            raise ValueError(f"\nMissing at least one path for Pascal VOC training set.")

        # if specific paths for validation are defined
        if val_images_paths_valid:
            dataset_paths["val_images_path"] = cfg.val_images_path
            dataset_paths["val_annotations_path"] = cfg.val_annotations_path
            dataset_paths["val_files_path"] = cfg.val_files_path
        elif cfg.val_files_path:
            # validation is a subset of training directory defined by cfg.val_files_path
            dataset_paths["val_images_path"] = cfg.train_images_path
            dataset_paths["val_annotations_path"] = cfg.train_annotations_path
            dataset_paths["val_files_path"] = cfg.val_files_path

        # if specific paths for test are defined
        if test_images_paths_valid:
            dataset_paths["test_images_path"] = cfg.test_images_path
            dataset_paths["test_annotations_path"] = cfg.test_annotations_path
            dataset_paths["test_files_path"] = cfg.test_files_path

    if mode in mode_groups.evaluation or extended_evaluation_group:  # extended evaluation is required for certain quantization modes
        if test_images_paths_valid:
            dataset_paths["test_images_path"] = cfg.test_images_path
            dataset_paths["test_annotations_path"] = cfg.test_annotations_path
            dataset_paths["test_files_path"] = cfg.test_files_path
        elif val_images_paths_valid:
            dataset_paths["val_images_path"] = cfg.val_images_path
            dataset_paths["val_annotations_path"] = cfg.val_annotations_path
            dataset_paths["val_files_path"] = cfg.val_files_path
        elif cfg.val_files_path and train_images_paths_valid:
            dataset_paths["val_images_path"] = cfg.train_images_path
            dataset_paths["val_annotations_path"] = cfg.train_annotations_path
            dataset_paths["val_files_path"] = cfg.val_files_path
        else:
            if train_images_paths_valid:
                dataset_paths["train_images_path"] = cfg.train_images_path
                dataset_paths["train_annotations_path"] = cfg.train_annotations_path
                dataset_paths["train_files_path"] = cfg.train_files_path
            else:
                raise ValueError(f"\nMissing at least one path for Pascal VOC training set.")

    # Paths used in a quantization
    if mode in mode_groups.quantization:
        if quantization_paths_valid:
            dataset_paths["quantization_path"] = cfg.quantization_path
        elif cfg.train_images_path:
            dataset_paths["train_images_path"] = cfg.train_images_path
           

    # Check the datasets
    for name in ["train_images_path", "train_annotations_path", "train_files_path",
                 "val_images_path", "val_annotations_path", "val_files_path",
                 "test_images_path", "test_annotations_path", "test_files_path",
                 "quantization_path"]:
        if name in dataset_paths:
            path = dataset_paths[name]
            if "_files_" not in name:
                if not os.path.isdir(path):
                    # check that we actually have a directory
                    raise FileNotFoundError(f"\nUnable to find the root directory of the {name[:-5]} set\n"
                                            f"Received path: {path}\n"
                                            "Please check the 'dataset' section of your configuration file.")
            else:
                if not os.path.isfile(path):
                    # check that we actually have a file
                    raise FileNotFoundError(f"\nUnable to find the file {name[:-5]} set\n"
                                            f"Received path: {path}\n"
                                            "Please check the 'dataset' section of your configuration file.")
            cfg[name] = dataset_paths[name]
        else:
            # Set to None the paths to datasets that are not needed,
            # otherwise the data loaders would them.
            cfg[name] = None


def parse_dataset_section(
    cfg: DictConfig,
    mode: str = None,
    mode_groups: DictConfig = None,
    extended_evaluation_group: bool = False,
    hardware_type: str = None,
    framework: str = None,
) -> None:
    """
            This function checks the preprocessing section of the config file.

            Arguments:
                cfg (DictConfig): The dataset configuration parameters as a DefaultMunch dictionary.
                mode (str): the operation mode for example: 'quantization', 'evaluation', 'chain_tqe'...
                mode_groups (dict): the operation mode group. Each mode, including chained mode belongs to one or more
                mode_groups like 'quantization', 'evaluation'...which induces some specific requirements on dataset
                availability.
                extended_evaluation_group (bool): Flag indicating whether the extended evaluation group is required, typically for certain quantization modes.

            Returns:
                None
        """

    legal = ["dataset_name", "dataset_subsetname", "class_names",  "classes_file_path",
             "train_images_path", "train_annotations_path", "train_files_path",
             "val_images_path", "val_annotations_path", "val_files_path", "validation_split",
             "test_images_path", "test_annotations_path", "test_files_path", "prediction_path",
             "quantization_path", "quantization_split", "person_lists_dir", 
             "check_image_files", "seed", "num_classes", "num_workers", "scales","eval_scales" ]


    required = []
    one_or_more = []
    if mode in mode_groups.training:
        required += ["train_images_path",]
    elif mode in mode_groups.evaluation:
        one_or_more += ["train_images_path", "test_images_path", "val_images_path"]
    check_config_attributes(cfg, specs={"legal": legal, "all": required, "one_or_more": one_or_more},
                            section="dataset")

    if not mode in ["quantization", "benchmarking", "chain_qb"]:
        one_or_more = []
        one_or_more += ["class_names", "classes_file_path"]
        check_config_attributes(cfg, specs={"legal": legal, "all": None, "one_or_more": one_or_more},
                                section="dataset")
        if cfg.class_name:
            print("[INFO] : Using provided class names from dataset.class_names")
        elif cfg.class_names == None:
            cfg.class_names = get_class_names_from_file(cfg)
            print("[INFO] : Found {} classes in label file {}".format(len(cfg.class_names), cfg.classes_file_path))   
        if hasattr(cfg, "class_names") and isinstance(cfg.class_names, (list, tuple)):
            cfg.num_classes = len(cfg.class_names)
    # Set default values of missing optional attributes
    if not cfg.dataset_name:
        cfg.dataset_name = "<unnamed>"
    if not cfg.validation_split:
        cfg.validation_split = 0.2
    cfg.check_image_files = cfg.check_image_files if cfg.check_image_files is not None else False
    cfg.seed = cfg.seed if cfg.seed else 123

    # Check the value of validation_split if it is set
    if cfg.validation_split:
        split = cfg.validation_split
        if split <= 0.0 or split >= 1.0:
            raise ValueError(f"\nThe value of `validation_split` should be > 0 and < 1. Received {split}\n"
                             "Please check the 'dataset' section of your configuration file.")

    # Check the value of quantization_split if it is set
    if cfg.quantization_split:
        split = cfg.quantization_split
        if split <= 0.0 or split > 1.0:
            raise ValueError(f"\nThe value of `quantization_split` should be > 0 and <= 1. Received {split}\n"
                             "Please check the 'dataset' section of your configuration file.")

    if "voc" in cfg.dataset_name:
        _check_dataset_paths_and_contents_pascal_voc(cfg, mode=mode, mode_groups=mode_groups, extended_evaluation_group=extended_evaluation_group)
    elif (
        cfg.dataset_name != "<unnamed>"
        and "pascal_voc" not in cfg.dataset_name
        and "cocostuff" not in cfg.dataset_name
        and not (framework == "torch" and cfg.dataset_name.lower() == "custom")
    ):
        supported_datasets = "pascal_voc and cocostuff"
        if framework == "torch":
            supported_datasets += ", or custom"
        raise ValueError(f"\nWe only support {supported_datasets} dataset formats. \n"
                         "Please check the 'dataset' section of your configuration file.")


def parse_preprocessing_section(cfg: DictConfig, mode: str = None, framework: str = None) -> None:
    """
        This function checks the preprocessing section of the config file.

        Arguments:
            cfg (DictConfig): The entire configuration file as a DefaultMunch dictionary.
            mode (str): the operation mode for example: 'quantization', 'evaluation'...

        Returns:
            None
    """

    legal = ["rescaling", "resizing", "color_mode", "mean", "std"]
    if mode == 'deployment':
        # removing the obligation to have rescaling for the 'deployment' mode
        required = ["resizing", "color_mode"]
        check_config_attributes(cfg, specs={"legal": legal, "all": required}, section="preprocessing")
    else:
        required = ["rescaling", "resizing", "color_mode"]
        if framework == "torch":
            required += ["mean", "std"]
        check_config_attributes(cfg, specs={"legal": legal, "all": required}, section="preprocessing")
        legal = ["scale", "offset"]
        check_config_attributes(cfg.rescaling, specs={"legal": legal, "all": legal}, section="preprocessing.rescaling")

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
                                 "mitchellcubic"]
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


def parse_data_augmentation_section(cfg: DictConfig) -> None:
    """
    This function checks the data augmentation section of the config file.
    The attribute that introduces the section is either `data_augmentation`
    or `custom_data_augmentation`. If it is `custom_data_augmentation`,
    the name of the data augmentation function that is provided must be
    different from `data_augmentation` as this is a reserved name.

    Arguments:
        cfg (DictConfig): The entire configuration file as a DefaultMunch dictionary.
        config_dict (Dict): The entire configuration file as a regular Python dictionary.

    Returns:
        None
    """

    if cfg.data_augmentation.random_periodic_resizing:
        # if not cfg.training.model or not cfg.training.model.output_stride:
        #     raise ValueError("\nAttribute `training.model.output_stride` is required "
        #                      "when using `random_periodic_resizing` data augmentation.\n"
        #                      "Please check your configuration file.")
        cdr = cfg.data_augmentation.random_periodic_resizing
        cdr.image_sizes = parse_random_periodic_resizing(cdr, 1.0)              

    cfg.data_augmentation = DefaultMunch.fromDict({
                                "function_name": "data_augmentation",
                                "config": cfg.data_augmentation
                            })
 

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
    postprocess_config_dict(config_dict, replace_none_string=True)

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
    mode_choices = ["training", "evaluation", "prediction", "deployment",
                    "quantization", "benchmarking", "chain_tqeb", "chain_tqe",
                    "chain_eqe", "chain_qb", "chain_eqeb", "chain_qd"]
    legal = ["model", "general", "operation_mode", "dataset", "preprocessing", "data_augmentation",
             "training", "quantization", "evaluation", "prediction", "tools",
             "benchmarking", "deployment", "mlflow", "hydra"]
    parse_top_level(cfg,
                    mode_groups=mode_groups,
                    mode_choices=mode_choices,
                    legal=legal)
    print(f"[INFO] : Running `{cfg.operation_mode}` operation mode")

    # Model section parsing (imported from common, as in audio)
    if cfg.model:
        model_legals = ["framework", "model_type", "model_path", "model_name", "alpha", "output_stride", "pretrained", "input_shape", "pretrained_dataset_name", "model_precision", "use_sync_bn"]
        model_required = ["model_type"]
        parse_model_section(cfg.model, cfg.operation_mode, mode_groups, model_legals, model_required)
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
        cfg.general = DefaultMunch.fromDict({"project_name": "<unnamed>"})
    legal = ["project_name", "logs_dir", "saved_models_dir", "deterministic_ops",
             "display_figures", "global_seed", "gpu_memory_limit", "num_threads_tflite"]
    cfg.use_case='semantic_segmentation'
    parse_general_section(cfg.general,
                          mode=cfg.operation_mode,
                          mode_groups=mode_groups,
                          legal=legal,
                          required=[],
                          output_dir = HydraConfig.get().runtime.output_dir)

    # Select hardware_type from yaml information
    check_hardware_type(cfg,
                        mode_groups)

    # Quantization section parsing
    if cfg.operation_mode in mode_groups.quantization:
        legal = ["quantizer", "quantization_type", "quantization_input_type", "quantization_output_type",
                         "export_dir", "granularity", "target_opset", "optimize", "operating_mode",
                         "onnx_quant_parameters", "onnx_extra_options", "iterative_quant_parameters", "calib_dataset_search_parameters"]
        parse_quantization_section(cfg.quantization,
                                   legal=legal)
        if cfg.quantization.operating_mode == "calib_dataset_search":
            search_params = cfg.quantization.calib_dataset_search_parameters
            if search_params is None or \
                search_params.created_dataset_path is None or \
                search_params.flex_parameters is None:
                raise ValueError(
                    "cfg.quantization.operating_mode is 'calib_dataset_search' but "
                    "'calib_dataset_search_parameters' is missing from the config. "
                    "Please add a 'quantization.calib_dataset_search_parameters' section "
                    "with 'created_dataset_path' and 'flex_parameters' to your yaml file."
                )

    # Dataset section parsing
    if not cfg.dataset:
        cfg.dataset = DefaultMunch.fromDict({})
    # in case operation_mode is 'quantization' and quantization operating_mode is one of 'full_auto' or 'calib_dataset_search', evaluation set are required
    if cfg.operation_mode == "quantization" and cfg.quantization:
        extended_evaluation_group = True if 'full_auto' in cfg.quantization.operating_mode or 'calib_dataset_search' in cfg.quantization.operating_mode else False
    else: extended_evaluation_group = False  
    parse_dataset_section(cfg.dataset,
                          mode=cfg.operation_mode,
                          mode_groups=mode_groups,
                          extended_evaluation_group=extended_evaluation_group,
                          hardware_type=cfg.hardware_type,
                          framework=getattr(cfg.model, "framework", None))

    # Preprocessing section parsing
    parse_preprocessing_section(cfg.preprocessing,
                                mode=cfg.operation_mode,
                                framework=getattr(cfg.model, "framework", None))

    # Training section parsing
    if cfg.operation_mode in mode_groups.training:
        if cfg.data_augmentation:
            parse_data_augmentation_section(cfg)
        legal = ["batch_size", "epochs", "optimizer", "dropout", "frozen_layers",
                 "callbacks", "dryrun", "trainer_name", 
                 "warmup_epochs", "print_interval", "checkpoint_interval", "scheduler"]
        parse_training_section(cfg.training,
                               legal=legal)
        if cfg.model.framework == "tf":
          cfg.training.trainer_name = "ss_trainer"
    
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
#    if cfg.operation_mode in (mode_groups.benchmarking + mode_groups.deployment) \
#        or cfg.operation_mode == "evaluation" \
#        or cfg.operation_mode == "prediction":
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
            # Append additional items if board is "NUCLEO-N657X0-Q"
            if cfg.deployment.hardware_setup.board == "NUCLEO-N657X0-Q":
                legal_hw += ["output"]
        else:
            legal = ["c_project_path", "board_deploy_path", "verbosity", "hardware_setup"]
            legal_hw = ["serie", "board", "ip_address", "stlink_serial_number"]
            if cfg.preprocessing.color_mode != "rgb":
                raise ValueError("\n Color mode used is not supported for deployment on MPU target "
                                 "\n Please use RGB format")
            if cfg.preprocessing.resizing.aspect_ratio != "fit":
                raise ValueError("\n Aspect ratio used is not supported for deployment on MPU target "
                                 "\n Please use FIT aspect ratio")
        parse_deployment_section(cfg.deployment,
                                 legal=legal,
                                 legal_hw=legal_hw)

    # MLFlow section parsing
    parse_mlflow_section(cfg.mlflow)
    return cfg
