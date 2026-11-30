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
from tsai.data import external as tsai_external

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
from time_series_regression.tsai_adapter.src.models.models import _MODEL_SPECS

# Derived automatically from the registry — add new models to _MODEL_SPECS only.
_SUPPORTED_MODELS = set(_MODEL_SPECS.keys())


def parse_preprocessing_section(cfg: DictConfig) -> None:
    """Parse TSR preprocessing options.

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
        "target_aggregation",
        "resampling_interpolation",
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

    _SUPPORTED_AGGREGATIONS = {"mean", "min", "max", "last"}
    if not getattr(cfg, "target_aggregation", None):
        cfg.target_aggregation = None
    else:
        agg = str(cfg.target_aggregation).lower()
        if agg not in _SUPPORTED_AGGREGATIONS:
            raise ValueError(
                f"\nUnsupported `preprocessing.target_aggregation` value: `{cfg.target_aggregation}`. "
                f"Supported values: {sorted(_SUPPORTED_AGGREGATIONS)}\n"
                "Please check the 'preprocessing' section of your configuration file."
            )
        cfg.target_aggregation = agg

    _SUPPORTED_RESAMPLING = {"linear", "zero_order_hold"}
    if not getattr(cfg, "resampling_interpolation", None):
        cfg.resampling_interpolation = None
    else:
        interp = str(cfg.resampling_interpolation).lower()
        if interp not in _SUPPORTED_RESAMPLING:
            raise ValueError(
                f"\nUnsupported `preprocessing.resampling_interpolation` value: "
                f"`{cfg.resampling_interpolation}`. "
                f"Supported values: {sorted(_SUPPORTED_RESAMPLING)}\n"
                "Please check the 'preprocessing' section of your configuration file."
            )
        cfg.resampling_interpolation = interp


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
    # to fetch a pretrained artifact from the model explorer. The presence of at least one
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
                f"\nUnsupported time_series_regression model `{cfg.model_name}`. Supported values are: {sorted(_SUPPORTED_MODELS)}\n"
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
                f"\nUnsupported model file extension `{extension}` for time_series_regression. Supported extensions are .onnx and .pkl\n"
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

    A path value may be:
    * A single string pointing to an ``.npz`` file.
    * A single string pointing to a single-file ``.csv`` file.
    * A single string pointing to a directory (DatasetFactory folder mode).

    Args:
        path: Path value from config (str).
        split_name: Split label for error messages.
        message: Suffix appended to ``FileNotFoundError`` messages.

    Raises:
        ValueError: When a YAML list is provided (CSV list mode is not supported).
        FileNotFoundError: When the referenced path does not exist on disk.
    """

    if isinstance(path, (list, ListConfig)):
        raise ValueError(
            f"\nSplit `{split_name}` path is a YAML list, which is not supported.\n"
            "Please provide a single directory path (DatasetFactory folder or single-session directory), "
            "an .npz file path, or a single .csv file path.\n"
            + message
        )
    else:
        path_str = str(path)
        if not os.path.isfile(path_str) and not os.path.isdir(path_str):
            raise FileNotFoundError(
                f"\nUnable to find the dataset file or folder for split `{split_name}`\n"
                f"Received path: {path}{message}"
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
        "sensors_to_use",
        "target_name",
        "csv_layout",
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
    #   tsai_monash        — Monash Time Series Regression Archive (auto-downloaded)
    #   tsai_npz           — explicit NPZ split files
    #   tsai_csv           — explicit single-file CSV splits
    #   tsai_datasetfactory — DatasetFactory folder-per-session layout
    #   tsai_regression    — legacy dispatch wrapper (backward-compatible)
    cfg.dataset_id = cfg.dataset_name
    if not cfg.dataset_id:
        cfg.dataset_id = "<unnamed>"

    # Resolve the registry key based on the data source.
    dataset_list = list(tsai_external.get_Monash_regression_list())
    _dataset_id_lower = cfg.dataset_id.lower()
    _canonical = next((n for n in dataset_list if n.lower() == _dataset_id_lower), None)
    if _canonical is not None:
        cfg.dataset_id = _canonical
        cfg.dataset_name = "tsai_monash"
    else:
        # Detect folder-mode (DatasetFactory) vs file-mode (NPZ or single-file CSV)
        _sample_path = next(
            (
                getattr(cfg, attr, None)
                for attr in ("training_path", "validation_path", "test_path", "quantization_path", "prediction_path")
                if getattr(cfg, attr, None)
            ),
            None,
        )
        if _sample_path and os.path.isdir(str(_sample_path)):
            cfg.dataset_name = "tsai_datasetfactory"
        elif _sample_path and str(_sample_path).lower().endswith(".csv"):
            cfg.dataset_name = "tsai_csv"
        elif _sample_path:
            cfg.dataset_name = "tsai_npz"
        else:
            cfg.dataset_name = "tsai_regression"  # fallback

    if not cfg.dataset_path:
        cfg.dataset_path = "./datasets"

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


    # sensors_to_use: optional list of CSV base-names (DatasetFactory folder mode), or
    # column names/integer positions (single-file CSV `long` layout — see _csv_loader.py).
    raw_sensors = getattr(cfg, "sensors_to_use", None)
    if raw_sensors:
        if not isinstance(raw_sensors, (list, ListConfig)):
            raise ValueError(
                "\n`dataset.sensors_to_use` must be a YAML list of names or integer positions. "
                f"Received type: {type(raw_sensors).__name__}\n"
                "Please check the 'dataset' section of your configuration file."
            )
        cfg.sensors_to_use = [s if isinstance(s, str) else int(s) for s in raw_sensors]
    else:
        cfg.sensors_to_use = []

    # target_name: optional CSV base-name(s) for the target signal (folder mode).
    # May be a single string (single-target) or a YAML list of strings (multi-target).
    raw_target = getattr(cfg, "target_name", None)
    if not raw_target:
        cfg.target_name = None
    elif isinstance(raw_target, (list, ListConfig)):
        cfg.target_name = [str(t).strip() for t in raw_target] or None
    else:
        cfg.target_name = str(raw_target).strip() or None

    # csv_layout: selects the single-file CSV loader's per-split layout.
    cfg.csv_layout = str(getattr(cfg, "csv_layout", None) or "long").strip().lower()
    if cfg.csv_layout not in ("long", "wide"):
        raise ValueError(
            f"\n`dataset.csv_layout` must be `long` or `wide`. Received: `{cfg.csv_layout}`\n"
            "Please check the 'dataset' section of your configuration file."
        )

    # target: unified column selector for the single-file CSV loader — name(s) (header
    # required) or integer position(s) (0-based, negative indices allowed). Defaults to
    # `-1` (last column). Set to `null` when a split's CSV file has no target column.
    # DefaultMunch returns None (not AttributeError) for a missing key, so getattr's own
    # default is never used — check membership explicitly to tell "omitted" from "null".
    raw_csv_target = cfg.target if "target" in cfg else -1
    if raw_csv_target is None:
        cfg.target = None
    elif isinstance(raw_csv_target, (list, ListConfig)):
        cfg.target = [t if isinstance(t, str) else int(t) for t in raw_csv_target]
    elif isinstance(raw_csv_target, str):
        cfg.target = raw_csv_target.strip()
    elif isinstance(raw_csv_target, int) and not isinstance(raw_csv_target, bool):
        cfg.target = int(raw_csv_target)
    else:
        raise ValueError("`dataset.target` must be a column name, an integer position, or a list of either.")

    # reshape_pattern / reshape_axes: einops pattern that unflattens a single-file CSV
    # `wide`-layout row into its per-sample shape. Mandatory for `csv_layout: wide`,
    # unused for `long` layout — validated against `csv_layout` in `_load_single_csv_split`.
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

    # Validate that each split path is a single string (directory, .npz file or .csv file), not a list.
    # To load multiple sessions, use a DatasetFactory folder with one sub-directory per session instead.
    for _attr in ("training_path", "validation_path", "test_path",
                  "quantization_path", "prediction_path"):
        _val = getattr(cfg, _attr, None)
        if _val is not None and not isinstance(_val, str):
            raise ValueError(
                f"\n`dataset.{_attr}` must be a single directory path, .npz file path, or .csv file path, "
                f"not a {type(_val).__name__}.\n"
                "To load multiple recording sessions, place each session in its own "
                "sub-directory under a shared root folder, then point "
                f"`dataset.{_attr}` to that root folder.\n"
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

    # For non-Monash datasets, validate that the required split paths exist on disk.
    if cfg.dataset_name != "tsai_monash":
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

def _parse_tsr_training_section(cfg: DictConfig) -> None:
    """Parse and validate the TSR ``training`` configuration section.

    Calls the common :func:`parse_training_section` for basic validation, then
    resolves the TSR-specific optimizer name, learning rate, weight decay and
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
        ],
    )

    if not getattr(cfg, "trainer_name", None):
        cfg.trainer_name = "tsai_regressor_trainer"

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
    cfg.use_case = "time_series_regression"

    if not cfg.general:
        cfg.general = DefaultMunch.fromDict({"project_name": "time_series_regression"})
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
        _parse_tsr_training_section(cfg.training)

    # Evaluation section parsing — TSR's only on-target-capable model artifact is the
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
        # Set TSR-specific defaults before delegating to the common quantization parser.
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