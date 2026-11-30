# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import os
from hydra.core.hydra_config import HydraConfig
from munch import DefaultMunch
from omegaconf import DictConfig, OmegaConf, ListConfig

from common.utils import (
    check_config_attributes,
    check_hardware_type,
    parse_benchmarking_section,
    parse_evaluation_section,
    parse_general_section,
    parse_mlflow_section,
    parse_prediction_section,
    parse_quantization_section,
    parse_tools_section,
    parse_training_section,
    parse_top_level,
    postprocess_config_dict,
)
from time_series_classification.tsai_adapter.src.datasets._ucr_loader import resolve_ucr_dataset_name
from time_series_classification.tsai_adapter.src.models.models import _MODEL_SPECS
from time_series_classification.tsai_adapter.src.training.losses import SUPPORTED_LOSSES

# Derived automatically from the registry — add new models to _MODEL_SPECS only.
_SUPPORTED_MODELS = set(_MODEL_SPECS.keys())


def parse_preprocessing_section(cfg: DictConfig) -> None:
    """Parse TSC preprocessing options.

    Args:
        cfg: `preprocessing` subsection of the runtime configuration.

    Returns:
        None. Mutates `cfg` with validated/defaulted attributes.
    """

    legal = [
        "apply_fft",
        "standardization",
        "window_length",
        "overlap",
    ]
    check_config_attributes(cfg, specs={"legal": legal, "all": []}, section="preprocessing")

    if not hasattr(cfg, "apply_fft") or cfg.apply_fft is None:
        cfg.apply_fft = False

    if not hasattr(cfg, "standardization") or cfg.standardization is None:
        cfg.standardization = False

    # Windowing — all optional
    if not getattr(cfg, "window_length", None):
        cfg.window_length = None
    else:
        cfg.window_length = int(cfg.window_length)
        if cfg.window_length < 1:
            raise ValueError(
                "\nThe value of `preprocessing.window_length` must be a positive integer. "
                f"Received {cfg.window_length}\n"
                "Please check the 'preprocessing' section of your configuration file."
            )

    if not getattr(cfg, "overlap", None):
        cfg.overlap = 0.0
    else:
        overlap = float(cfg.overlap)
        if not (0.0 <= overlap < 1.0):
            raise ValueError(
                "\nThe value of `preprocessing.overlap` must be in the range [0.0, 1.0). "
                f"Received {overlap}\n"
                "Please check the 'preprocessing' section of your configuration file."
            )
        cfg.overlap = overlap


def parse_model_section(cfg: DictConfig, mode: str, mode_groups: DictConfig) -> None:
    """Parse and validate the ``model`` configuration section.

    Args:
        cfg: ``model`` subsection of the runtime configuration.
        mode: Active operation mode string.
        mode_groups: Grouped mode lists used to determine required attributes.

    Returns:
        None. Mutates ``cfg`` with validated and defaulted attributes.

    Raises:
        ValueError: If neither ``model_name`` nor ``model_path`` is provided,
            or if the model name or file extension is unsupported.
        FileNotFoundError: If ``model_path`` points to a non-existent file.
    """
    legal = ["framework", "model_name", "model_path", "model_precision", "input_shape", "arch_params", "pretrained_dataset_name"]
    required = []
    # model_path is no longer required — model_name + model_precision can be used
    # to fetch a pretrained artifact from the storage. The presence of at least one
    # source (model_name or model_path) is enforced below.
    check_config_attributes(cfg, specs={"legal": legal, "all": required}, section="model")

    model_name = getattr(cfg, "model_name", None)
    model_path = getattr(cfg, "model_path", None)
    model_sources = [name for name, value in (("model_name", model_name), ("model_path", model_path)) if value]
    if len(model_sources) == 0:
        raise ValueError(
            "\nExpecting one of the following model source attributes to be set: model_name, model_path\n"
            "Please check your configuration file."
        )
    if len(model_sources) > 1:
        raise ValueError(
            "\nThe following model source attributes are mutually exclusive and more than one is set: "
            f"{', '.join(model_sources)}\nPlease check your configuration file."
        )

    if model_name:
        model_name = str(model_name).lower()
        # Only enforce the model registry when a model actually needs to be built from
        # scratch (training). For evaluation/quantization/benchmarking/prediction,
        # model_name is just the lookup key used to resolve a pretrained artifact (onnx/pkl)
        # via the models_urls.py registry. Zoo variants (e.g. `fcnplusres`, `fcnplusres64`,
        # `inceptiontime16`) are mapped to their tsai architecture in `_MODEL_VARIANTS`.
        if mode in mode_groups.training and model_name not in _SUPPORTED_MODELS:
            raise ValueError(
                f"\nUnsupported time_series_classification model `{cfg.model_name}`. Supported values are: {sorted(_SUPPORTED_MODELS)}\n"
                "Please check the 'model' section of your configuration file."
            )
        cfg.model_name = model_name

    if model_path:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"\nUnable to find model file at path: {model_path}\n"
                "Please check the 'model.model_path' attribute in your configuration file."
            )
        extension = os.path.splitext(str(model_path))[1].lower()
        if extension not in [".onnx", ".pkl"]:
            raise ValueError(
                f"\nUnsupported model file extension `{extension}` for time_series_classification. Supported extensions are .onnx and .pkl\n"
                "Please check the 'model.model_path' attribute in your configuration file."
            )
        if mode in mode_groups.training and extension != ".pkl":
            raise ValueError(
                "\nFor training with `model.model_path`, only `.pkl` tsai learner files are supported.\n"
                "Please provide a `.pkl` learner for training, or use `.onnx` only for evaluation/quantization/benchmarking."
            )

    cfg.framework = "torch"
    if not hasattr(cfg, "arch_params"):
        cfg.arch_params = None
    if not hasattr(cfg, "input_shape"):
        cfg.input_shape = None


def _check_split_paths(path, split_name: str, message: str) -> None:
    """Validate that a split path exists on disk.

    A path value must be a single string pointing to an ``.npz`` file or a ``.csv`` file.

    Args:
        path: Path value from config (str).
        split_name: Split label for error messages.
        message: Suffix appended to ``FileNotFoundError`` messages.

    Raises:
        ValueError: When a YAML list or a file with an unsupported extension is provided.
        FileNotFoundError: When the referenced file does not exist on disk.
    """

    if isinstance(path, (list, ListConfig)):
        raise ValueError(
            f"\nSplit `{split_name}` path is a YAML list, which is not supported.\n"
            "Please provide a single .npz file path or a single .csv file path.\n"
            + message
        )
    path_str = str(path)
    if not os.path.isfile(path_str):
        raise FileNotFoundError(
            f"\nUnable to find the dataset file for split `{split_name}`\n"
            f"Received path: {path}{message}"
        )
    if os.path.splitext(path_str)[1].lower() not in (".npz", ".csv"):
        raise ValueError(
            f"\nUnsupported dataset file `{path}` for split `{split_name}`. Expected a .npz or a .csv file.{message}"
        )


def parse_dataset_section(cfg: DictConfig, mode: str, mode_groups: DictConfig) -> None:
    """Parse and validate the ``dataset`` configuration section.

    Args:
        cfg: Full runtime configuration.
        mode: Active operation mode string.
        mode_groups: Grouped mode lists used to determine required dataset paths.

    Returns:
        None. Mutates ``cfg.dataset`` with validated and defaulted attributes.

    Raises:
        FileNotFoundError: If any required dataset path does not exist.
        ValueError: If ``validation_split`` or ``test_split`` are out of range.
    """
    legal = [
        "dataset_name",
        "dataset_subsetname",
        "dataset_path",
        "training_path",
        "validation_path",
        "test_path",
        "quantization_path",
        "prediction_path",
        "validation_split",
        "test_split",
        "quantization_split",
        "seed",
        "class_names",
        "classes_file_path",
        "target",
        "reshape_pattern",
        "reshape_axes",
    ]
    required = []
    one_or_more = []
    if mode in mode_groups.training:
        one_or_more += ["training_path", "dataset_name"]
    elif mode in mode_groups.evaluation:
        one_or_more += ["test_path", "validation_path", "dataset_name"]
    elif mode in mode_groups.quantization:
        one_or_more += ["quantization_path", "training_path", "dataset_name"]
    elif mode in mode_groups.prediction:
        one_or_more += ["prediction_path", "dataset_name"]

    preprocessing_cfg = getattr(cfg, "preprocessing", None)
    standardization_enabled = bool(getattr(preprocessing_cfg, "standardization", False))
    # if standardization is enabled in preprocessing, then training_path is required
    if standardization_enabled:
        one_or_more += ["training_path", "dataset_name"]

    cfg = cfg.dataset
    check_config_attributes(cfg, specs={"legal": legal, "all": required, "one_or_more": one_or_more}, section="dataset")

    # Save the user-supplied dataset identifier and resolve the registry key.
    # The registry key selects which data-loader wrapper is invoked:
    #   tsai_ucr — any univariate/multivariate classification dataset of the tsai UCR/UEA list
    #              (read from `dataset.dataset_path` or downloaded); used when no split path is set
    #   tsai_npz — explicit NPZ split files
    #   tsai_csv — explicit single-file CSV splits (one sample per row)
    cfg.dataset_id = cfg.dataset_name
    if not cfg.dataset_id:
        cfg.dataset_id = "<unnamed>"

    _split_paths = [
        getattr(cfg, attr, None)
        for attr in ("training_path", "validation_path", "test_path", "quantization_path", "prediction_path")
    ]
    _sample_path = next((p for p in _split_paths if p), None)
    _canonical = resolve_ucr_dataset_name(cfg.dataset_id)
    if _sample_path is None:
        if _canonical is None:
            raise ValueError(
                f"\n`dataset.dataset_name: {cfg.dataset_id}` is not a tsai univariate/multivariate classification "
                "dataset and no dataset file path is set.\n"
                "Use a dataset name of the tsai UCR/UEA list (e.g. ECG200, FordA, BasicMotions), or provide "
                "`dataset.training_path` (and optionally `validation_path`, `test_path`, ...) pointing to .npz or .csv files."
            )
        cfg.dataset_id = _canonical
        cfg.dataset_name = "tsai_ucr"
    elif str(_sample_path).lower().endswith(".csv"):
        cfg.dataset_name = "tsai_csv"
    else:
        cfg.dataset_name = "tsai_npz"

    if not cfg.dataset_path:
        cfg.dataset_path = "./datasets"

    # The validation/test splits generated from the training data (and therefore the standardization statistics,
    # which are computed on the remaining training samples) must be identical in every service: the defaults
    # apply in all operation modes.
    if not cfg.validation_split:
        cfg.validation_split = 0.2
    if not cfg.test_split:
        cfg.test_split = 0.2
    if not cfg.quantization_split:
        cfg.quantization_split = 1.0 if mode in mode_groups.quantization else 0.0
    elif mode not in mode_groups.quantization:
        cfg.quantization_split = 0.0

    cfg.seed = cfg.seed if cfg.seed else 123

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


    # class_names: optional explicit list of class labels. Its order defines the class ids (the index of a
    # label is the model output unit). When omitted, the classes are the sorted labels found in the dataset.
    raw_class_names = getattr(cfg, "class_names", None)
    classes_file_path = getattr(cfg, "classes_file_path", None)
    if not raw_class_names and classes_file_path:
        if not isinstance(classes_file_path, str):
            raise ValueError("`dataset.classes_file_path` must be a path string.")
        if not os.path.isfile(classes_file_path):
            raise FileNotFoundError(
                f"\nUnable to find the class names file: {classes_file_path}\n"
                "Please check the 'dataset.classes_file_path' attribute in your configuration file."
            )
        with open(classes_file_path, "r", encoding="utf-8") as class_file:
            raw_class_names = [line.strip() for line in class_file if line.strip()]
        if not raw_class_names:
            raise ValueError(f"`dataset.classes_file_path` contains no class names: {classes_file_path}")

    if not raw_class_names:
        cfg.class_names = None
    elif isinstance(raw_class_names, (list, ListConfig)):
        cfg.class_names = [str(c).strip() for c in raw_class_names]
        if len(cfg.class_names) < 2 or len(set(cfg.class_names)) != len(cfg.class_names):
            raise ValueError(
                "\n`dataset.class_names` must list at least 2 distinct class labels. "
                f"Received: {list(raw_class_names)}\n"
                "Please check the 'dataset' section of your configuration file."
            )
    else:
        raise ValueError(
            "\n`dataset.class_names` must be a YAML list of class labels. "
            f"Received type: {type(raw_class_names).__name__}\n"
            "Please check the 'dataset' section of your configuration file."
        )

    # target: label column of single-file CSV splits — column name (header required) or integer position
    # (0-based, negative indices allowed). Defaults to `-1` (last column). Set to `null` when a split's CSV
    # file has no label column (e.g. a prediction file).
    # DefaultMunch returns None (not AttributeError) for a missing key, so getattr's own
    # default is never used — check membership explicitly to tell "omitted" from "null".
    raw_csv_target = cfg.target if "target" in cfg else -1
    if raw_csv_target is None:
        cfg.target = None
    elif isinstance(raw_csv_target, str):
        cfg.target = raw_csv_target.strip()
    elif isinstance(raw_csv_target, int) and not isinstance(raw_csv_target, bool):
        cfg.target = int(raw_csv_target)
    else:
        raise ValueError("`dataset.target` must be a column name or an integer position.")

    # reshape_pattern / reshape_axes: einops pattern that unflattens a single-file CSV row
    # (one sample per row) into its (channels, time) shape, e.g. "n (c t) -> n c t" with
    # `reshape_axes: {c: 3}`. Defaults to a univariate series ("n t -> n 1 t").
    cfg.reshape_pattern = getattr(cfg, "reshape_pattern", None)
    if cfg.reshape_pattern is not None:
        cfg.reshape_pattern = str(cfg.reshape_pattern).strip() or None
    raw_reshape_axes = getattr(cfg, "reshape_axes", None)
    if raw_reshape_axes is None:
        cfg.reshape_axes = {}
    elif not isinstance(raw_reshape_axes, dict):
        raise ValueError("`dataset.reshape_axes` must be a mapping of axis names to positive integer sizes.")
    else:
        try:
            cfg.reshape_axes = {str(name): int(size) for name, size in raw_reshape_axes.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError("`dataset.reshape_axes` must be a mapping of axis names to positive integer sizes.") from exc
        if any(size <= 0 for size in cfg.reshape_axes.values()):
            raise ValueError("All values in `dataset.reshape_axes` must be positive integers.")

    # Validate that each split path is a single string (.npz file or .csv file), not a list.
    for _attr in ("training_path", "validation_path", "test_path",
                  "quantization_path", "prediction_path"):
        _val = getattr(cfg, _attr, None)
        if _val is not None and not isinstance(_val, str):
            raise ValueError(
                f"\n`dataset.{_attr}` must be a single .npz file path or .csv file path, "
                f"not a {type(_val).__name__}.\n"
                f"Please check the 'dataset.{_attr}' attribute in your configuration file."
            )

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

    if standardization_enabled:
        dataset_paths += [(cfg.training_path, "training"),]

    if mode in mode_groups.quantization and not cfg.quantization_path:
        dataset_paths += [(cfg.training_path, "training"),]

    # Deduplicate while preserving order (chain modes add some paths from both training and evaluation groups)
    _seen: list = []
    dataset_paths = [item for item in dataset_paths if item not in _seen and not _seen.append(item)]

    # For file-based datasets, validate that the required split paths exist on disk.
    if cfg.dataset_name != "tsai_ucr":
        for path, name in dataset_paths:
            message = f"\nPlease check the 'dataset.{name}_path' attribute in your configuration file."
            print(f"[INFO] : Checking {name} dataset path: {path}")
            _check_split_paths(path, name, message)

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

def _parse_tsc_training_section(cfg: DictConfig) -> None:
    """Parse and validate the TSC ``training`` configuration section.

    Calls the common :func:`parse_training_section` for basic validation, then
    resolves the TSC-specific loss, optimizer name, learning rate, weight decay and
    early-stopping attributes that are embedded in the nested ``optimizer`` dict.

    Args:
        cfg: ``training`` subsection of the runtime configuration.
    """
    parse_training_section(
        cfg,
        legal=[
            "trainer_name",
            "batch_size",
            "epochs",
            "optimizer",
            "learning_rate",
            "weight_decay",
            "early_stopping",
            "loss",
            "label_smoothing",
        ],
    )

    if not getattr(cfg, "trainer_name", None):
        cfg.trainer_name = "tsai_classifier_trainer"

    # Loss: cross-entropy on integer class ids; `weighted_cross_entropy` weights each class by the
    # inverse of its training frequency (imbalanced datasets); `label_smoothing` softens the targets.
    cfg.loss = str(cfg.loss).strip().lower() if getattr(cfg, "loss", None) else "cross_entropy"
    if cfg.loss not in SUPPORTED_LOSSES:
        raise ValueError(
            f"\nUnsupported `training.loss` value: `{cfg.loss}`. Supported values: {list(SUPPORTED_LOSSES)}\n"
            "Please check the 'training' section of your configuration file."
        )
    cfg.label_smoothing = 0.0 if getattr(cfg, "label_smoothing", None) is None else float(cfg.label_smoothing)
    if not 0.0 <= cfg.label_smoothing < 1.0:
        raise ValueError(
            f"\nThe value of `training.label_smoothing` must be in the range [0.0, 1.0). Received {cfg.label_smoothing}\n"
            "Please check the 'training' section of your configuration file."
        )

    learning_rate = getattr(cfg, "learning_rate", None)
    weight_decay = getattr(cfg, "weight_decay", None)

    optimizer_cfg = getattr(cfg, "optimizer", None)
    if optimizer_cfg:
        if isinstance(optimizer_cfg, str):
            optimizer_cfg = DefaultMunch.fromDict({optimizer_cfg: None})
            cfg.optimizer = optimizer_cfg
        optimizer_names = list(optimizer_cfg.keys())
        if not optimizer_names:
            raise ValueError("\nEmpty 'training.optimizer' section.")
        optimizer_name = optimizer_names[0]
        cfg.optimizer_name = optimizer_name
        optimizer_args = getattr(optimizer_cfg, optimizer_name)
        if optimizer_args is not None:
            learning_rate = getattr(optimizer_args, "learning_rate", learning_rate)
            weight_decay = getattr(optimizer_args, "weight_decay", weight_decay)
    else:
        cfg.optimizer_name = "Adam"

    cfg.learning_rate = 1e-3 if learning_rate is None else float(learning_rate)
    cfg.weight_decay = 0.0 if weight_decay is None else float(weight_decay)

    early_stopping = getattr(cfg, "early_stopping", None)
    if early_stopping is None:
        cfg.early_stopping = DefaultMunch.fromDict({"patience": 0})
    elif isinstance(early_stopping, dict):
        cfg.early_stopping = DefaultMunch.fromDict(early_stopping)
    elif not hasattr(early_stopping, "patience"):
        cfg.early_stopping.patience = 0

    # Quantity monitored by early stopping / best-checkpoint saving.
    monitor = getattr(cfg.early_stopping, "monitor", None)
    cfg.early_stopping.monitor = str(monitor).strip().lower() if monitor else "valid_loss"
    if cfg.early_stopping.monitor not in ("valid_loss", "accuracy"):
        raise ValueError(
            f"\nUnsupported `training.early_stopping.monitor` value: `{cfg.early_stopping.monitor}`. "
            "Supported values: ['valid_loss', 'accuracy']\n"
            "Please check the 'training' section of your configuration file."
        )


def get_config(config_data: DictConfig) -> DefaultMunch:
    """Parse, validate, and return the full runtime configuration.

    Args:
        config_data: Raw Hydra ``DictConfig`` object loaded from the YAML file.

    Returns:
        DefaultMunch: Validated and post-processed configuration object with
            all sections filled in and defaults applied.

    Raises:
        ValueError: If any required section or attribute is missing or invalid.
        FileNotFoundError: If referenced model or dataset paths do not exist.
    """
    config_dict = OmegaConf.to_container(config_data)
    postprocess_config_dict(config_dict)

    cfg = DefaultMunch.fromDict(config_dict)
    mode_groups = DefaultMunch.fromDict(
        {
            "training": ["training", "chain_tb", "chain_tbqeb", "chain_tqe"],
            "evaluation": ["evaluation", "chain_tqe", "chain_eqe", "chain_eqeb"],
            "benchmarking": ["benchmarking", "chain_tb", "chain_tbqeb", "chain_qb", "chain_eqeb"],
            "quantization": ["quantization", "chain_tbqeb", "chain_tqe", "chain_eqe", "chain_qb", "chain_eqeb"],
            "deployment": [],
            "prediction": ["prediction"],
            "compression": [],
        }
    )
    parse_top_level(
        cfg,
        mode_groups=mode_groups,
        mode_choices=[
            "training",
            "quantization",
            "evaluation",
            "benchmarking",
            "prediction",
            "chain_tb",
            "chain_tbqeb",
            "chain_tqe",
            "chain_eqe",
            "chain_qb",
            "chain_eqeb",
        ],
        legal=[
            "general",
            "model",
            "operation_mode",
            "dataset",
            "training",
            "evaluation",
            "prediction",
            "mlflow",
            "quantization",
            "preprocessing",
            "tools",
            "benchmarking",
        ],
    )
    print(f"[INFO] : Running '{cfg.operation_mode}' operation mode")
    cfg.use_case = "time_series_classification"

    if not cfg.general:
        cfg.general = DefaultMunch.fromDict({"project_name": "time_series_classification"})
    parse_general_section(
        cfg.general,
        mode=cfg.operation_mode,
        mode_groups=mode_groups,
        legal=[
            "project_name",
            "model_path",
            "logs_dir",
            "saved_models_dir",
            "deterministic_ops",
            "display_figures",
            "global_seed",
            "gpu_memory_limit",
            "num_threads_tflite",
        ],
        required=[],
        output_dir=HydraConfig.get().runtime.output_dir,
    )

    parse_model_section(cfg.model, mode=cfg.operation_mode, mode_groups=mode_groups)
    # Set model_precision: float32 for training (we always produce float outputs from training),
    # default to float32 for non-training modes if not already specified.
    if cfg.operation_mode in mode_groups.training:
        cfg.model.model_precision = "float32"
    elif not getattr(cfg.model, "model_precision", None):
        cfg.model.model_precision = "float32"
    # Auto-set pretrained_dataset_name from dataset for get_full_model_path
    if cfg.model and not getattr(cfg.model, "pretrained_dataset_name", None):
        if cfg.dataset and cfg.dataset.dataset_name:
            cfg.model.pretrained_dataset_name = cfg.dataset.dataset_name

    if not cfg.preprocessing:
        cfg.preprocessing = DefaultMunch.fromDict({})
    if cfg.operation_mode != "benchmarking":
        parse_preprocessing_section(cfg.preprocessing)

    if not cfg.dataset:
        cfg.dataset = DefaultMunch.fromDict({})
    if cfg.operation_mode != "benchmarking":
        parse_dataset_section(cfg, mode=cfg.operation_mode, mode_groups=mode_groups)

    if cfg.operation_mode in mode_groups.training:
        _parse_tsc_training_section(cfg.training)

    # Evaluation section parsing — TSC's only on-target-capable model artifact is the
    # exported ONNX model; `target`/`profile`/etc. let users run evaluation on an
    # emulated or real STM32N6 target instead of the host.
    if cfg.operation_mode in mode_groups.evaluation:
        if "evaluation" not in cfg:
            cfg.evaluation = DefaultMunch.fromDict({})
        parse_evaluation_section(
            cfg.evaluation,
            legal=["target", "profile", "input_type", "output_type", "input_chpos", "output_chpos",
                   "batch_size"],
        )

    # Prediction section parsing — same rationale as evaluation above.
    if cfg.operation_mode in mode_groups.prediction:
        if "prediction" not in cfg:
            cfg.prediction = DefaultMunch.fromDict({})
        parse_prediction_section(cfg.prediction)

    check_hardware_type(cfg, mode_groups)
    if (
        cfg.operation_mode in mode_groups.benchmarking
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
        parse_tools_section(cfg.tools, cfg.operation_mode, cfg.hardware_type)

    if cfg.operation_mode in mode_groups.benchmarking:
        parse_benchmarking_section(cfg.benchmarking)

    if not cfg.quantization:
        cfg.quantization = DefaultMunch.fromDict({})
    if cfg.operation_mode in mode_groups.quantization:
        legal = ["quantizer", "quantization_type", "quantization_input_type", "quantization_output_type",
                         "export_dir", "granularity", "target_opset", "optimize", "operating_mode",
                         "onnx_quant_parameters", "onnx_extra_options", "iterative_quant_parameters", "calib_dataset_search_parameters"]
        # Set TSC-specific defaults before delegating to the common quantization parser.
        if not getattr(cfg.quantization, "quantization_type", None):
            cfg.quantization.quantization_type = "PTQ"
        if not getattr(cfg.quantization, "quantizer", None):
            cfg.quantization.quantizer = "onnx_quantizer"
        parse_quantization_section(
            cfg.quantization,
            legal=legal,
        )

    parse_mlflow_section(cfg.mlflow)

    return cfg