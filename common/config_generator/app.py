# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Build, validate, serve, and launch YAML configurations for the UI."""

from __future__ import annotations

import ast
import base64
import copy
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from typing import Any
from urllib.parse import quote
from uuid import uuid4

from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from flask import abort, jsonify, redirect, request, send_from_directory
import yaml

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

try:
    from . import catalog_db
except ImportError:  # pragma: no cover
    catalog_db = None


def require_catalog_db():
    """Return the catalog module after verifying its SQLite snapshot exists."""

    if catalog_db is None:
        raise RuntimeError(
            "common.config_generator.catalog_db is required for "
            "DB-backed YAML generation."
        )
    if not catalog_db.is_catalog_db_configured():
        raise RuntimeError(
            "common/catalog/modelzoo_catalog.sqlite is required to use the "
            "catalog-backed YAML generator."
        )
    return catalog_db


def normalize_catalog_framework(value: Any) -> str:
    """Map framework aliases to the catalog names, defaulting to TensorFlow."""

    normalized = str(value or "").strip().lower()
    if normalized in {"torch", "pytorch", "pt"}:
        return "pytorch"
    if normalized in {"tensorflow", "tf", "keras"}:
        return "tensorflow"
    return "tensorflow"


def normalize_catalog_frameworks(values: list[str]) -> list[str]:
    """Normalize and deduplicate framework names while preserving their order."""

    normalized_values: list[str] = []
    for value in values:
        normalized = normalize_catalog_framework(value)
        if normalized not in normalized_values:
            normalized_values.append(normalized)
    return normalized_values or ["tensorflow"]


def order_operation_modes(modes: list[str]) -> list[str]:
    """Deduplicate modes and return supported entries in the UI display order."""

    unique_modes = [str(mode) for mode in dict.fromkeys(modes) if mode]
    return [mode for mode in OPERATION_MODE_ORDER if mode in unique_modes]


def is_pose_training_operation_mode(operation_mode: Any) -> bool:
    normalized_mode = str(operation_mode or "").strip().lower()
    return normalized_mode == "training" or (
        normalized_mode.startswith("chain_")
        and "t" in normalized_mode.removeprefix("chain_")
    )


def is_services_root(path: Path) -> bool:
    """Return whether a path has the files required by the services repository."""

    return (
        (
            path
            / "common"
            / "config_generator"
            / "yaml_generator.py"
        ).exists()
        and (path / "common" / "config_generator" / "app.py").exists()
        and (path / "README.md").exists()
    )


def discover_root_dir() -> Path:
    """Locate the services root from the working directory or this module path."""

    candidate_paths: list[Path] = []

    candidate_paths.append(Path.cwd().resolve())
    candidate_paths.append(Path(__file__).resolve().parent)
    candidate_paths.append(Path(__file__).resolve().parent.parent)

    for candidate in candidate_paths:
        for path in [candidate, *candidate.parents]:
            if is_services_root(path):
                return path

    return Path(__file__).resolve().parents[2]


def dedupe_paths(paths: list[Path]) -> list[Path]:
    """Resolve and deduplicate paths with case-insensitive comparison."""

    unique_paths: list[Path] = []
    seen: set[str] = set()

    for path in paths:
        resolved_path = path.resolve()
        normalized = str(resolved_path).lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        unique_paths.append(resolved_path)

    return unique_paths


ROOT_DIR = discover_root_dir()
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
REACT_FRONTEND_DIR = Path(__file__).resolve().parent / "yaml-generator-ui"
REACT_FRONTEND_DIST_DIR = REACT_FRONTEND_DIR / "dist"
YAML_IMPORT_VALIDATOR_PATH = (
    Path(__file__).resolve().parent / "yaml_import_validator.py"
)
try:
    YAML_VALIDATION_TIMEOUT_SECONDS = max(
        1,
        int(os.environ.get("YAML_GENERATOR_VALIDATION_TIMEOUT", "350")),
    )
except ValueError:
    YAML_VALIDATION_TIMEOUT_SECONDS = 120
MODEL_PRESET_TOP_LEVEL_KEYS = (
    "general",
    "model",
    "dataset",
    "class_names",
    "classes_file_path",
    "preprocessing",
    "quantization",
    "training",
    "benchmarking",
    "deployment",
    "data_augmentation",
)

FRAMEWORK_LABELS = {
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
}

FRAMEWORK_DIR_NAMES = {
    "pytorch": ["torch", "pytorch", "pt"],
}

SERVICES_CONFIG_SKIP_DIRS = {
    "checkpoints",
    "datasets",
    "docs",
}

SERVICES_CONFIG_SKIP_FILENAMES = {
    "user_config.yaml",
    "user_config_pt.yaml",
    "pt_user_config.yaml",
    "dataset_config.yaml",
}

OPERATION_MODE_ORDER = [
    "training",
    "evaluation",
    "prediction",
    "deployment",
    "quantization",
    "benchmarking",
    "chain_tqeb",
    "chain_tqe",
    "chain_eqe",
    "chain_qb",
    "chain_eqeb",
    "chain_qd",
    "chain_tb",
    "chain_tbqeb",
]

TRAINING_OPERATION_MODES = {
    "training",
    "chain_tqe",
    "chain_tqeb",
    "chain_tb",
    "chain_tbqeb",
}

OBJECT_DETECTION_MODE_SECTIONS_BY_OPERATION_MODE = {
    "training": {"training"},
    "evaluation": {"evaluation"},
    "prediction": {"prediction"},
    "deployment": {"deployment"},
    "quantization": {"quantization"},
    "benchmarking": {"benchmarking"},
    "compression": {"compression"},
    "chain_tqeb": {"training", "quantization", "evaluation", "benchmarking"},
    "chain_tqe": {"training", "quantization", "evaluation"},
    "chain_eqe": {"evaluation", "quantization"},
    "chain_qb": {"quantization", "benchmarking"},
    "chain_eqeb": {"evaluation", "quantization", "benchmarking"},
    "chain_qd": {"quantization", "deployment"},
}

TSAI_USE_CASES = {
    "time_series_classification",
    "time_series_regression",
}

PRETRAINED_DATASET_UI_MODES = {
    "human_activity_recognition": {"evaluation", "deployment"},
    "hand_posture": {"evaluation"},
    "gaze_estimation": {"training", "benchmarking"},
}

HAND_POSTURE_PRETRAINED_DATASET_NAMES = (
    "st_vl53l5cx_8classes",
    "st_vl53l8cx_8classes",
)

CHECKPOINT_MODEL_PRECISION_MODES = {
    "evaluation",
    "benchmarking",
    "prediction",
}

CHECKPOINT_MODEL_PRECISIONS = (
    "w8a8_ptq",
    "w4w8a8_ptq",
    "w8a16_ptq_qmn",
    "w8a8a16_ptq_qmn",
)

OBJECT_DETECTION_TF_PRETRAINED_DATASET_NAMES = (
    "coco_person",
    "coco",
    "custom_dataset_st_person",
)

GAZE_ESTIMATION_PRETRAINED_DATASET_NAMES_BY_MODE = {
    "training": ("imagenet", "ethxgaze"),
    "benchmarking": ("ethxgaze",),
}

GAZE_ESTIMATION_MODEL_PRECISIONS_BY_MODE = {
    "evaluation": ("float32", "w8a8_ptq"),
    "prediction": ("float32", "w8a8_ptq"),
}

SUPPORTED_MODEL_NAMES_BY_USE_CASE = {
    "arc_fault_detection": (
        "st_conv_freq",
        "st_conv_time",
        "st_dense_freq",
    ),
    "depth_estimation": ("fastdepth",),
}

FRAMEWORKS_BY_USE_CASE = {
    "time_series_classification": ("pytorch",),
    "time_series_regression": ("pytorch",),
}

SUPPORTED_DATASET_NAMES_BY_USE_CASE = {
    "hand_posture": ("st_vl53l5cx", "st_vl53l8cx"),
    "time_series_classification": (
        "custom_home_devices",
        "ACSF1",
        "Adiac",
        "AllGestureWiimoteX",
        "AllGestureWiimoteY",
        "AllGestureWiimoteZ",
        "ArrowHead",
        "Beef",
        "BeetleFly",
        "BirdChicken",
        "BME",
        "Car",
        "CBF",
        "Chinatown",
        "ChlorineConcentration",
        "CinCECGTorso",
        "Coffee",
        "Computers",
        "CricketX",
        "CricketY",
        "CricketZ",
        "Crop",
        "DiatomSizeReduction",
        "DistalPhalanxOutlineAgeGroup",
        "DistalPhalanxOutlineCorrect",
        "DistalPhalanxTW",
        "DodgerLoopDay",
        "DodgerLoopGame",
        "DodgerLoopWeekend",
        "Earthquakes",
        "ECG200",
        "ECG5000",
        "ECGFiveDays",
        "ElectricDevices",
        "EOGHorizontalSignal",
        "EOGVerticalSignal",
        "EthanolLevel",
        "FaceAll",
        "FaceFour",
        "FacesUCR",
        "FiftyWords",
        "Fish",
        "FordA",
        "FordB",
        "FreezerRegularTrain",
        "FreezerSmallTrain",
        "Fungi",
        "GestureMidAirD1",
        "GestureMidAirD2",
        "GestureMidAirD3",
        "GesturePebbleZ1",
        "GesturePebbleZ2",
        "GunPoint",
        "GunPointAgeSpan",
        "GunPointMaleVersusFemale",
        "GunPointOldVersusYoung",
        "Ham",
        "HandOutlines",
        "Haptics",
        "Herring",
        "HouseTwenty",
        "InlineSkate",
        "InsectEPGRegularTrain",
        "InsectEPGSmallTrain",
        "InsectWingbeatSound",
        "ItalyPowerDemand",
        "LargeKitchenAppliances",
        "Lightning2",
        "Lightning7",
        "Mallat",
        "Meat",
        "MedicalImages",
        "MelbournePedestrian",
        "MiddlePhalanxOutlineAgeGroup",
        "MiddlePhalanxOutlineCorrect",
        "MiddlePhalanxTW",
        "MixedShapesRegularTrain",
        "MixedShapesSmallTrain",
        "MoteStrain",
        "NonInvasiveFetalECGThorax1",
        "NonInvasiveFetalECGThorax2",
        "OliveOil",
        "OSULeaf",
        "PhalangesOutlinesCorrect",
        "Phoneme",
        "PickupGestureWiimoteZ",
        "PigAirwayPressure",
        "PigArtPressure",
        "PigCVP",
        "PLAID",
        "Plane",
        "PowerCons",
        "ProximalPhalanxOutlineAgeGroup",
        "ProximalPhalanxOutlineCorrect",
        "ProximalPhalanxTW",
        "RefrigerationDevices",
        "Rock",
        "ScreenType",
        "SemgHandGenderCh2",
        "SemgHandMovementCh2",
        "SemgHandSubjectCh2",
        "ShakeGestureWiimoteZ",
        "ShapeletSim",
        "ShapesAll",
        "SmallKitchenAppliances",
        "SmoothSubspace",
        "SonyAIBORobotSurface1",
        "SonyAIBORobotSurface2",
        "StarLightCurves",
        "Strawberry",
        "SwedishLeaf",
        "Symbols",
        "SyntheticControl",
        "ToeSegmentation1",
        "ToeSegmentation2",
        "Trace",
        "TwoLeadECG",
        "TwoPatterns",
        "UMD",
        "UWaveGestureLibraryAll",
        "UWaveGestureLibraryX",
        "UWaveGestureLibraryY",
        "UWaveGestureLibraryZ",
        "Wafer",
        "Wine",
        "WordSynonyms",
        "Worms",
        "WormsTwoClass",
        "Yoga",
        "ArticularyWordRecognition",
        "AtrialFibrillation",
        "BasicMotions",
        "CharacterTrajectories",
        "Cricket",
        "DuckDuckGeese",
        "EigenWorms",
        "Epilepsy",
        "ERing",
        "EthanolConcentration",
        "FaceDetection",
        "FingerMovements",
        "HandMovementDirection",
        "Handwriting",
        "Heartbeat",
        "InsectWingbeat",
        "JapaneseVowels",
        "Libras",
        "LSST",
        "MotorImagery",
        "NATOPS",
        "PEMS-SF",
        "PenDigits",
        "PhonemeSpectra",
        "RacketSports",
        "SelfRegulationSCP1",
        "SelfRegulationSCP2",
        "SpokenArabicDigits",
        "StandWalkJump",
        "UWaveGestureLibrary",
    ),
    "time_series_regression": (
        "AppliancesEnergy",
        "AustraliaRainfall",
        "BeijingPM10Quality",
        "BeijingPM25Quality",
        "BenzeneConcentration",
        "Covid3Month",
        "floodmodeling1",
        "FloodModeling2",
        "FloodModeling3",
        "HouseholdPowerConsumption1",
        "HouseholdPowerConsumption2",
        "IEEEPPG",
        "LiveFuelMoistureContent",
        "NewsHeadlineSentiment",
        "NewsTitleSentiment",
        "electric_motor_temperature",
        "electric_motor_temperature_multi",
    ),
}

EMPTY_DATASET_SUBSET_OPTION = "__none__"

OBJECT_DETECTION_COCO_CLASS_NAMES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

DATASET_FILTER_RULES = {
    "object_detection": {
        "tensorflow": {
            "dataset_names": ("coco", "custom_dataset", "voc"),
            "formats": {
                "coco": ("coco", "darknet_yolo", "voc"),
                "custom_dataset": ("coco", "darknet_yolo", "voc"),
                "voc": ("coco", "darknet_yolo", "voc"),
            },
            "subsets": {
                "coco": ("person",),
                "custom_dataset": ("st_person",),
                "voc": (),
            },
            "optional_subsets": ("coco", "voc"),
            "pretrained_dataset_names": OBJECT_DETECTION_TF_PRETRAINED_DATASET_NAMES,
        },
        "pytorch": {
            "dataset_names": ("coco", "voc"),
            "formats": {"coco": ("coco",), "voc": ("voc",)},
            "subsets": {"coco": ("person",), "voc": ()},
            "optional_subsets": ("coco", "voc"),
            "pretrained_dataset_names": ("voc", "coco", "coco_person"),
        },
    },
    "pose_estimation": {
        "tensorflow": {
            "dataset_names": ("custom_dataset", "coco", "custom_coco"),
            "subsets": {
                "custom_dataset": (
                    "head_468kpts",
                    "hands_21kpts",
                    "person_17kpts",
                ),
                "coco": ("person_17kpts",),
                "custom_coco": ("person_17kpts",),
            },
            "optional_subsets": (),
        },
    },
    "neural_style_transfer": {
        "tensorflow": {
            "dataset_names": ("coco",),
            "subsets": {"coco": ("picasso_muse",)},
            "optional_subsets": (),
        },
    },
    "semantic_segmentation": {
        "pytorch": {
            "dataset_names": ("cocostuff", "cocostuff_person"),
            "subsets": {"cocostuff": (), "cocostuff_person": ()},
            "optional_subsets": ("cocostuff", "cocostuff_person"),
        },
        "tensorflow": {
            "dataset_names": ("coco_voc",),
            "subsets": {"coco_voc": ("person",)},
            "optional_subsets": (),
        },
    },
    "hand_posture": {
        "tensorflow": {
            "dataset_names": ("st_vl53l5cx", "st_vl53l8cx"),
            "subsets": {
                "st_vl53l5cx": ("8classes",),
                "st_vl53l8cx": ("8classes",),
            },
            "optional_subsets": (),
        },
    },
}

OBJECT_DETECTION_MODEL_TYPES_BY_FRAMEWORK = {
    "tensorflow": (
        "st_yololcv1",
        "st_yoloxn",
        "yolo26n",
        "yolov11n",
        "yolov2t",
        "yolov5u",
        "yolov8n",
    ),
    "pytorch": ("ssd", "st_yolod"),
}

OBJECT_DETECTION_TRAINABLE_TF_MODEL_TYPES = (
    "st_yololcv1",
    "st_yoloxn",
)

OBJECT_DETECTION_MODEL_PRECISIONS = (
    "float32",
    "w8a8_ptq",
    "w8a8_ptq_pertensor",
    "w4w8a8_ptq",
)

OBJECT_DETECTION_QUANTIZATION_OPERATION_MODES = {
    "quantization",
    "chain_tqeb",
    "chain_tqe",
    "chain_eqe",
    "chain_qb",
    "chain_eqeb",
    "chain_qd",
}

OBJECT_DETECTION_FLOAT32_ONLY_OPERATION_MODES = (
    TRAINING_OPERATION_MODES
    | OBJECT_DETECTION_QUANTIZATION_OPERATION_MODES
    | {"compression"}
)

OBJECT_DETECTION_DATASET_FORMATS_BY_FRAMEWORK = {
    "tensorflow": ("coco", "darknet_yolo", "voc"),
    "pytorch": ("coco", "voc"),
}

SEMANTIC_SEGMENTATION_PRETRAINED_MODEL_NAME = (
    "st_deeplabv3_mnv2_a050_s16_asppv2"
)

SEMANTIC_SEGMENTATION_TRAINABLE_MODEL_NAMES = (
    "deeplabv3_mnv2_a050_s16_asppv1",
    "st_deeplabv3_rn50v1_s16_asppv2",
    "st_deeplabv3_rn50v1_s16_asppv1",
    SEMANTIC_SEGMENTATION_PRETRAINED_MODEL_NAME,
)

SEMANTIC_SEGMENTATION_TRAINING_MODES = {
    "training",
    "chain_tqe",
    "chain_tqeb",
}

SEMANTIC_SEGMENTATION_CHANNEL_LAST_SHAPES = (
    (256, 256, 3),
    (320, 320, 3),
    (416, 416, 3),
)

SEMANTIC_SEGMENTATION_CHANNEL_FIRST_SHAPES = (
    (3, 256, 256),
    (3, 320, 320),
    (3, 416, 416),
)

SEMANTIC_SEGMENTATION_TF_QUANTIZED_PRECISIONS = (
    "w8a8_ptq",
    "w4w8a8_ptq",
)

POSE_ESTIMATION_TRAINING_MODEL_TYPE = "heatmaps_spe"
POSE_ESTIMATION_TRAINING_MODEL_NAME = (
    "st_movenet_lightning_a100_heatmaps"
)

OPTIONAL_INPUT_SHAPE_WITH_MODEL_PATH_USE_CASES = {
    "face_detection",
    "object_detection",
    "pose_estimation",
}

ONNX_QUANTIZATION_OPERATING_MODES = (
    "default",
    "inspection",
    "full_auto_w4w8a8",
    "full_auto_w8a8a16",
    "calib_dataset_search",
)

QUANTIZATION_QUANTIZERS_BY_USE_CASE = {
    "arc_fault_detection": ("TFlite_converter", "Onnx_quantizer"),
    "audio_event_detection": ("TFlite_converter", "Onnx_quantizer"),
    "face_detection": ("TFlite_converter", "Onnx_quantizer"),
    "gaze_estimation": ("Onnx_quantizer",),
    "image_classification": ("TFlite_converter", "Onnx_quantizer"),
    "object_detection": ("TFlite_converter", "Onnx_quantizer"),
    "pose_estimation": ("TFlite_converter", "Onnx_quantizer"),
    "re_identification": ("TFlite_converter", "Onnx_quantizer"),
    "semantic_segmentation": ("TFlite_converter", "Onnx_quantizer"),
    "speech_enhancement": ("Onnx_quantizer",),
    "time_series_classification": ("Onnx_quantizer",),
    "time_series_regression": ("Onnx_quantizer",),
}

ONNX_QUANTIZATION_OPERATING_MODES_BY_USE_CASE = {
    "arc_fault_detection": tuple(
        mode
        for mode in ONNX_QUANTIZATION_OPERATING_MODES
        if mode != "calib_dataset_search"
    ),
    "audio_event_detection": ONNX_QUANTIZATION_OPERATING_MODES,
    "face_detection": ("default",),
    "gaze_estimation": ("default",),
    "image_classification": ONNX_QUANTIZATION_OPERATING_MODES,
    "object_detection": ONNX_QUANTIZATION_OPERATING_MODES,
    "pose_estimation": ONNX_QUANTIZATION_OPERATING_MODES,
    "re_identification": ("default",),
    "semantic_segmentation": ONNX_QUANTIZATION_OPERATING_MODES,
    "speech_enhancement": (),
    "time_series_classification": tuple(
        mode
        for mode in ONNX_QUANTIZATION_OPERATING_MODES
        if mode != "calib_dataset_search"
    ),
    "time_series_regression": tuple(
        mode
        for mode in ONNX_QUANTIZATION_OPERATING_MODES
        if mode != "calib_dataset_search"
    ),
}

MODE_SECTION_KEYS = {
    "training",
    "evaluation",
    "prediction",
    "deployment",
    "quantization",
    "benchmarking",
    "compression",
}

IGNORED_USE_CASE_DIRS = {
    ".git",
    ".github",
    "_internal",
    "api",
    "app",
    "application_code",
    "common",
    "docker",
    "docs",
    "tutorials",
    "Validation",
}
IGNORED_USE_CASE_NAMES = {name.lower() for name in IGNORED_USE_CASE_DIRS}

HIDDEN_FORM_PATHS = {
    "framework",
    "model.framework",
    "operation_mode",
}
DATASET_CLASS_METADATA_KEYS = ("class_names", "classes_file_path")


class CompactList(list):
    """List serialized in YAML flow style instead of block style."""

    pass


def load_yaml_file(file_path: Path) -> dict[str, Any]:
    with file_path.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream) or {}
    return loaded if isinstance(loaded, dict) else {}


@lru_cache(maxsize=None)
def load_cached_yaml_file(file_path: str) -> dict[str, Any]:
    return load_yaml_file(Path(file_path))


def normalize_yaml_comment_line(line: str) -> str:
    comment = line.strip()
    if comment.startswith("#"):
        comment = comment[1:].strip()
    return comment.strip("# -=")


def find_inline_yaml_comment(line: str) -> str:
    """Extract an inline YAML comment while ignoring hashes inside quotes."""

    quote: str | None = None
    escaped = False
    for index, character in enumerate(line):
        if escaped:
            escaped = False
            continue
        if character == "\\" and quote == '"':
            escaped = True
            continue
        if character in {"'", '"'}:
            if quote is None:
                quote = character
            elif quote == character:
                quote = None
            continue
        if (
            character == "#"
            and quote is None
            and (index == 0 or line[index - 1].isspace())
        ):
            return normalize_yaml_comment_line(line[index:])
    return ""


def extract_yaml_comments(yaml_text: str) -> dict[str, str]:
    """Map dotted YAML field paths to their inline comments."""

    lines = yaml_text.splitlines()
    root_node = yaml.compose(yaml_text)
    comments: dict[str, str] = {}

    def visit(node: Any, parent_path: tuple[str, ...] = ()) -> None:
        if not isinstance(node, yaml.MappingNode):
            return

        for key_node, value_node in node.value:
            if not isinstance(key_node, yaml.ScalarNode):
                continue
            field_path = parent_path + (str(key_node.value),)
            line_index = key_node.start_mark.line
            inline_comment = find_inline_yaml_comment(lines[line_index])
            if inline_comment:
                comments[".".join(field_path)] = inline_comment

            visit(value_node, field_path)

    visit(root_node)
    return comments


@lru_cache(maxsize=None)
def load_cached_yaml_comments(file_path: str) -> dict[str, str]:
    yaml_text = Path(file_path).read_text(encoding="utf-8")
    return extract_yaml_comments(yaml_text)


PAGE_STYLE = {
    "minHeight": "100vh",
    "padding": "28px",
    "background": "transparent",
    "fontFamily": "Segoe UI, Arial, sans-serif",
    "color": "#525A63",
}

CARD_STYLE = {
    "border": "1px solid rgba(166, 173, 181, 0.74)",
    "borderRadius": "20px",
    "padding": "18px",
    "backgroundColor": "#ffffff",
    "boxShadow": "0 18px 40px rgba(79, 93, 107, 0.14)",
}

FIELD_STYLE = {"marginBottom": "14px"}

LABEL_STYLE = {
    "display": "block",
    "fontWeight": "600",
    "marginBottom": "6px",
    "color": "#03234B",
}

INPUT_STYLE = {
    "width": "100%",
    "padding": "10px 12px",
    "borderRadius": "14px",
    "border": "1px solid #A6ADB5",
    "fontFamily": "Consolas, Monaco, monospace",
    "backgroundColor": "#EEEFF1",
    "color": "#03234B",
}

SECTION_STYLE = {
    "borderLeft": "4px solid #3CB4E6",
    "paddingLeft": "16px",
    "marginTop": "18px",
}

BUTTON_STYLE = {
    "padding": "12px 18px",
    "border": "1px solid #FFD200",
    "borderRadius": "999px",
    "backgroundColor": "#FFD200",
    "color": "#03234B",
    "cursor": "pointer",
    "fontWeight": "600",
    "fontFamily": "Segoe UI, Arial, sans-serif",
    "fontSize": "15px",
    "lineHeight": "1.2",
    "textAlign": "center",
    "whiteSpace": "nowrap",
    "width": "180px",
    "display": "inline-flex",
    "alignItems": "center",
    "justifyContent": "center",
}

SECONDARY_BUTTON_STYLE = {
    "padding": "12px 18px",
    "border": "1px solid #FFD200",
    "borderRadius": "999px",
    "backgroundColor": "#FFD200",
    "color": "#03234B",
    "cursor": "pointer",
    "fontWeight": "600",
    "fontFamily": "Segoe UI, Arial, sans-serif",
    "fontSize": "15px",
    "lineHeight": "1.2",
    "textAlign": "center",
    "whiteSpace": "nowrap",
    "width": "180px",
    "display": "inline-flex",
    "alignItems": "center",
    "justifyContent": "center",
}

CUSTOM_MODE_BUTTON_STYLE = {
    **SECONDARY_BUTTON_STYLE,
    "border": "1px solid #A6ADB5",
    "backgroundColor": "#EEEFF1",
}

REMOVE_AUGMENTATION_BUTTON_STYLE = {
    "padding": "8px 12px",
    "border": "1px solid #D5D9DE",
    "borderRadius": "999px",
    "backgroundColor": "#EEEFF1",
    "color": "#525A63",
    "cursor": "pointer",
    "fontWeight": "600",
    "fontFamily": "Segoe UI, Arial, sans-serif",
    "fontSize": "13px",
    "lineHeight": "1.1",
    "textAlign": "center",
    "whiteSpace": "nowrap",
    "width": "96px",
    "display": "inline-flex",
    "alignItems": "center",
    "justifyContent": "center",
}

RUNS_ROOT_DIR = ROOT_DIR / ".yaml_generator_runs"
EXPERIMENT_RUNS: dict[str, dict[str, Any]] = {}
HARDWARE_METRIC_HISTORY: dict[str, dict[str, Any]] = {}
HARDWARE_HISTORY_LIMIT = 45

NOTICE_STYLE = {
    "marginTop": "10px",
    "padding": "10px 12px",
    "borderRadius": "14px",
    "backgroundColor": "#fff4bf",
    "color": "#03234B",
    "border": "1px solid #ffe880",
}

AUGMENTATION_TECHNIQUE_ROW_STYLE = {
    "display": "flex",
    "alignItems": "center",
    "justifyContent": "space-between",
    "gap": "12px",
    "padding": "10px 12px",
    "borderRadius": "14px",
    "backgroundColor": "#EEEFF1",
    "border": "1px solid #D5D9DE",
}


def parse_version_parts(version_text: str) -> tuple[int, ...]:
    version_parts = re.findall(r"\d+", version_text)
    if not version_parts:
        return ()
    return tuple(int(part) for part in version_parts)


def split_env_path_values(raw_value: str | None) -> list[Path]:
    if not raw_value:
        return []

    return [
        Path(part.strip().strip('"')).expanduser()
        for part in raw_value.split(os.pathsep)
        if part.strip().strip('"')
    ]


def get_existing_windows_drive_roots() -> list[Path]:
    drive_roots: list[Path] = []
    for drive_letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        drive_root = Path(f"{drive_letter}:/")
        if drive_root.exists():
            drive_roots.append(drive_root)
    return drive_roots


def build_windows_search_roots() -> list[Path]:
    drive_roots = get_existing_windows_drive_roots()
    system_drive = Path(f"{os.environ.get('SystemDrive', 'C:')}/")
    home_dir = Path.home()

    candidate_roots: list[Path] = [
        Path("C:/ST"),
        home_dir / "ST",
        home_dir / "AppData" / "Local",
        home_dir / "AppData" / "Roaming",
    ]

    for env_name in (
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "LOCALAPPDATA",
        "APPDATA",
        "USERPROFILE",
    ):
        candidate_roots.extend(split_env_path_values(os.environ.get(env_name)))

    for drive_root in drive_roots:
        candidate_roots.extend(
            [
                drive_root / "ST",
                drive_root / "STMicroelectronics",
                drive_root / "Program Files",
                drive_root / "Program Files (x86)",
            ]
        )
        if drive_root != system_drive:
            candidate_roots.append(drive_root)

    return [
        path for path in dedupe_paths(candidate_roots) if path.exists()
    ]


def collect_tool_env_candidates(
    env_var_names: tuple[str, ...],
) -> list[Path]:
    env_candidates: list[Path] = []
    for env_name in env_var_names:
        env_candidates.extend(split_env_path_values(os.environ.get(env_name)))
    return dedupe_paths(env_candidates)


def expand_candidate_to_executables(
    candidate: Path,
    executable_name: str,
    relative_hints: tuple[Path, ...],
) -> list[Path]:
    if (
        candidate.is_file()
        and candidate.name.lower() == executable_name.lower()
    ):
        return [candidate]

    if not candidate.exists() or not candidate.is_dir():
        return []

    expanded_candidates = [candidate / executable_name]
    expanded_candidates.extend(candidate / hint for hint in relative_hints)
    return expanded_candidates


def directory_name_matches_tokens(
    directory_name: str,
    preferred_tokens: tuple[str, ...],
) -> bool:
    normalized_name = directory_name.lower()
    return any(token in normalized_name for token in preferred_tokens)


def discover_executables_in_roots(
    executable_name: str,
    search_roots: list[Path],
    preferred_tokens: tuple[str, ...],
    max_depth: int = 5,
    max_results: int = 24,
) -> list[Path]:
    """Find executables in bounded directory walks biased toward known tokens."""

    matches: list[Path] = []
    seen_matches: set[str] = set()

    for search_root in search_roots:
        if not search_root.exists() or not search_root.is_dir():
            continue

        for current_root, dir_names, file_names in os.walk(search_root):
            current_path = Path(current_root)
            try:
                depth = len(current_path.relative_to(search_root).parts)
            except ValueError:
                depth = max_depth

            if depth >= max_depth:
                dir_names[:] = []
            elif depth >= 2:
                dir_names[:] = [
                    directory_name
                    for directory_name in dir_names
                    if directory_name_matches_tokens(
                        directory_name,
                        preferred_tokens,
                    )
                ]

            matching_files = [
                file_name
                for file_name in file_names
                if file_name.lower() == executable_name.lower()
            ]
            for file_name in matching_files:
                executable_path = current_path / file_name
                normalized_path = str(executable_path.resolve()).lower()
                if normalized_path in seen_matches:
                    continue

                seen_matches.add(normalized_path)
                matches.append(executable_path)
                if len(matches) >= max_results:
                    return matches

    return matches


def get_candidate_version_key(executable_path: Path) -> tuple[int, ...]:
    for path_part in reversed(executable_path.parts):
        version_key = parse_version_parts(path_part)
        if version_key:
            return version_key
    return ()


def get_candidate_sort_key(
    executable_path: Path,
) -> tuple[tuple[int, ...], float, str]:
    """Build a deterministic version, modification-time, and path sort key."""

    try:
        modified_time = executable_path.stat().st_mtime
    except OSError:
        modified_time = 0.0

    return (
        get_candidate_version_key(executable_path),
        modified_time,
        str(executable_path).lower(),
    )


def pick_latest_executable(
    candidates: list[Path],
) -> str | None:
    existing_candidates = [
        candidate for candidate in candidates if candidate.exists()
    ]
    if not existing_candidates:
        return None

    existing_candidates.sort(key=get_candidate_sort_key)
    return str(existing_candidates[-1])


def should_scan_for_local_tools() -> bool:
    return os.environ.get(
        "YAML_GENERATOR_SCAN_LOCAL_TOOLS",
        "",
    ).strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def find_latest_stedgeai_executable() -> str | None:
    relative_hints = (
        Path("stedgeai.exe"),
        Path("Utilities") / "windows" / "stedgeai.exe",
        Path("STEdgeAI") / "Utilities" / "windows" / "stedgeai.exe",
    )
    env_candidates = collect_tool_env_candidates(
        (
            "STEDGEAI_EXE",
            "STEDGEAI_PATH",
            "STEDGEAI_HOME",
            "STEDGEAI_ROOT",
            "ST_EDGE_AI_EXE",
            "ST_EDGE_AI_PATH",
            "ST_EDGE_AI_HOME",
            "ST_EDGE_AI_ROOT",
        )
    )
    direct_candidates: list[Path] = []
    for env_candidate in env_candidates:
        direct_candidates.extend(
            expand_candidate_to_executables(
                env_candidate,
                "stedgeai.exe",
                relative_hints,
            )
        )

    path_candidate = shutil.which("stedgeai.exe") or shutil.which("stedgeai")
    if path_candidate:
        direct_candidates.append(Path(path_candidate))
    if not should_scan_for_local_tools():
        return pick_latest_executable(dedupe_paths(direct_candidates))

    search_roots = build_windows_search_roots()
    search_roots.extend(
        env_candidate.parent for env_candidate in env_candidates
    )

    discovered_candidates = discover_executables_in_roots(
        "stedgeai.exe",
        dedupe_paths(search_roots),
        preferred_tokens=("st", "stm32", "edge", "ai"),
    )
    return pick_latest_executable(
        dedupe_paths(direct_candidates + discovered_candidates)
    )


@lru_cache(maxsize=1)
def find_latest_cubeide_executable() -> str | None:
    relative_hints = (
        Path("stm32cubeide.exe"),
        Path("STM32CubeIDE") / "stm32cubeide.exe",
        Path("STM32CubeIDE") / "stm32cubeidec.exe",
    )
    env_candidates = collect_tool_env_candidates(
        (
            "STM32CUBEIDE_EXE",
            "STM32CUBEIDE_PATH",
            "STM32CUBEIDE_HOME",
            "STM32CUBEIDE_ROOT",
            "CUBEIDE_EXE",
            "CUBEIDE_PATH",
            "CUBEIDE_HOME",
            "CUBEIDE_ROOT",
        )
    )
    direct_candidates: list[Path] = []
    for env_candidate in env_candidates:
        direct_candidates.extend(
            expand_candidate_to_executables(
                env_candidate,
                "stm32cubeide.exe",
                relative_hints,
            )
        )

    path_candidate = (
        shutil.which("stm32cubeide.exe")
        or shutil.which("stm32cubeidec.exe")
        or shutil.which("stm32cubeide")
    )
    if path_candidate:
        direct_candidates.append(Path(path_candidate))
    if not should_scan_for_local_tools():
        return pick_latest_executable(dedupe_paths(direct_candidates))

    search_roots = build_windows_search_roots()
    search_roots.extend(
        env_candidate.parent for env_candidate in env_candidates
    )

    discovered_candidates = discover_executables_in_roots(
        "stm32cubeide.exe",
        dedupe_paths(search_roots),
        preferred_tokens=("st", "stm32", "cube", "ide"),
    )
    return pick_latest_executable(
        dedupe_paths(direct_candidates + discovered_candidates)
    )


def should_autofill_tool_path(value: Any) -> bool:
    if value in (None, ""):
        return True
    if not isinstance(value, str):
        return False
    return any(token in value for token in ("<", ">", "*"))


def autofill_local_tool_paths(config: dict[str, Any]) -> dict[str, Any]:
    tools_config = config.get("tools")
    if not isinstance(tools_config, dict):
        return config

    stedgeai_config = tools_config.get("stedgeai")
    if isinstance(stedgeai_config, dict):
        current_stedgeai = stedgeai_config.get("path_to_stedgeai")
        if should_autofill_tool_path(current_stedgeai):
            latest_stedgeai = find_latest_stedgeai_executable()
            if latest_stedgeai:
                stedgeai_config["path_to_stedgeai"] = latest_stedgeai

    current_cubeide = tools_config.get("path_to_cubeIDE")
    if should_autofill_tool_path(current_cubeide):
        latest_cubeide = find_latest_cubeide_executable()
        if latest_cubeide:
            tools_config["path_to_cubeIDE"] = latest_cubeide

    return config


def build_yaml_import_report(
    imported_config: dict[str, Any],
    template_config: dict[str, Any],
) -> dict[str, list[Any]]:
    """Compare imported YAML with a template and report changes and conflicts."""

    changed_paths: list[str] = []
    unknown_paths: list[str] = []
    unknown_sections: list[str] = []
    conflicts: list[dict[str, str]] = []

    def value_type_name(value: Any) -> str:
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, dict):
            return "mapping"
        if isinstance(value, (list, tuple)):
            return "sequence"
        if isinstance(value, int):
            return "integer"
        if isinstance(value, float):
            return "number"
        return "string"

    def values_have_compatible_types(imported: Any, expected: Any) -> bool:
        if expected is None or imported is None:
            return True
        if isinstance(imported, (list, tuple)) and isinstance(expected, str):
            try:
                parsed_expected = ast.literal_eval(expected)
            except (SyntaxError, ValueError):
                parsed_expected = None
            if isinstance(parsed_expected, (list, tuple)):
                return all(
                    isinstance(item, (int, float))
                    and not isinstance(item, bool)
                    for item in parsed_expected
                )
        if isinstance(expected, bool) or isinstance(imported, bool):
            return isinstance(expected, bool) and isinstance(imported, bool)
        if isinstance(expected, (int, float)) and isinstance(
            imported, (int, float)
        ):
            return True
        if isinstance(expected, (list, tuple)):
            return isinstance(imported, (list, tuple))
        return type(imported) is type(expected)

    def collect_unknown_leaves(value: Any, path: tuple[str, ...]) -> None:
        if isinstance(value, dict):
            if not value:
                unknown_paths.append(".".join(path))
                return
            for key, child_value in value.items():
                collect_unknown_leaves(child_value, (*path, str(key)))
            return
        unknown_paths.append(".".join(path))

    def compare_values(
        imported: Any,
        expected: Any,
        path: tuple[str, ...],
    ) -> None:
        field_path = ".".join(path)
        if isinstance(imported, dict) and isinstance(expected, dict):
            for key, imported_value in imported.items():
                child_path = (*path, str(key))
                if key not in expected:
                    if isinstance(imported_value, dict):
                        unknown_sections.append(".".join(child_path))
                    collect_unknown_leaves(imported_value, child_path)
                    continue
                compare_values(imported_value, expected[key], child_path)
            return

        if not values_have_compatible_types(imported, expected):
            conflicts.append(
                {
                    "actualType": value_type_name(imported),
                    "expectedType": value_type_name(expected),
                    "path": field_path,
                }
            )

        if imported != expected:
            changed_paths.append(field_path)

    compare_values(imported_config, template_config, ())
    return {
        "changedPaths": sorted(set(filter(None, changed_paths))),
        "conflicts": conflicts,
        "unknownPaths": sorted(set(filter(None, unknown_paths))),
        "unknownSections": sorted(set(filter(None, unknown_sections))),
    }


@lru_cache(maxsize=None)
def load_field_specs_for_use_case(use_case: str) -> dict[str, Any]:
    del use_case
    return {}


class BlankYamlValue:
    """Sentinel serialized as an empty YAML null value."""

    pass


class QuotedYamlString(str):
    """String retaining its original YAML quote style and source text."""

    def __new__(
        cls,
        value: str,
        quote_style: str = '"',
        source_text: str | None = None,
    ) -> QuotedYamlString:
        instance = super().__new__(cls, value)
        instance.quote_style = quote_style
        instance.source_text = source_text
        return instance


class CompactListDumper(yaml.SafeDumper):
    """Safe YAML dumper supporting the generator's custom scalar types."""

    def ignore_aliases(self, data: Any) -> bool:
        if isinstance(data, BlankYamlValue):
            return True
        return super().ignore_aliases(data)


def _represent_compact_list(
    dumper: yaml.SafeDumper,
    data: CompactList,
) -> yaml.nodes.SequenceNode:
    return dumper.represent_sequence(
        "tag:yaml.org,2002:seq",
        list(data),
        flow_style=True,
    )


def _represent_blank_yaml_value(
    dumper: yaml.SafeDumper,
    data: BlankYamlValue,
) -> yaml.nodes.ScalarNode:
    del data
    return dumper.represent_scalar("tag:yaml.org,2002:null", "")


def _represent_quoted_yaml_string(
    dumper: yaml.SafeDumper,
    data: QuotedYamlString,
) -> yaml.nodes.ScalarNode:
    return dumper.represent_scalar(
        "tag:yaml.org,2002:str",
        str(data),
        style=data.quote_style,
    )


CompactListDumper.add_representer(CompactList, _represent_compact_list)
CompactListDumper.add_representer(
    BlankYamlValue,
    _represent_blank_yaml_value,
)
CompactListDumper.add_representer(
    QuotedYamlString,
    _represent_quoted_yaml_string,
)


def parse_tuple_literal(value: Any) -> tuple[Any, ...] | None:
    if not isinstance(value, str):
        return None

    stripped_value = value.strip()
    if not stripped_value.startswith("(") or not stripped_value.endswith(")"):
        return None

    try:
        parsed_value = ast.literal_eval(stripped_value)
    except (SyntaxError, ValueError):
        return None

    if isinstance(parsed_value, tuple):
        return parsed_value

    return None


def parse_sequence_literal(value: Any) -> list[Any] | tuple[Any, ...] | None:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return value
    if not isinstance(value, str):
        return None

    stripped_value = value.strip()
    if not stripped_value:
        return None
    if not (
        (
            stripped_value.startswith("(")
            and stripped_value.endswith(")")
        )
        or (
            stripped_value.startswith("[")
            and stripped_value.endswith("]")
        )
    ):
        return None

    try:
        parsed_value = ast.literal_eval(stripped_value)
    except (SyntaxError, ValueError):
        return None

    if isinstance(parsed_value, (list, tuple)):
        return parsed_value

    return None


def normalize_class_names_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return [str(item) for item in value]
    if isinstance(value, list):
        return [str(item) for item in value]
    if not isinstance(value, str) or not value.strip():
        return value

    parsed_value = parse_sequence_literal(value)
    if parsed_value is None:
        try:
            parsed_value = yaml.safe_load(value)
        except yaml.YAMLError:
            return value
    if not isinstance(parsed_value, (list, tuple)):
        return value
    return [str(item) for item in parsed_value]


def prepare_value_for_dump(
    value: Any,
    parent_path: tuple[str, ...] = (),
) -> Any:
    if isinstance(value, QuotedYamlString):
        return value
    if isinstance(value, dict):
        quote_override_keys = parent_path in {
            (
                "quantization",
                "onnx_extra_options",
                "weights_tensor_override",
            ),
            (
                "quantization",
                "onnx_extra_options",
                "activations_tensor_override",
            ),
        }
        return {
            QuotedYamlString(str(key), "'")
            if quote_override_keys and str(key) in {"quant_type", "axis"}
            else key: prepare_value_for_dump(
                item,
                parent_path + (str(key),),
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        quote_list_items = parent_path in {
            ("quantization", "onnx_quant_parameters", "op_types_to_quantize"),
            ("quantization", "onnx_quant_parameters", "nodes_to_quantize"),
            ("quantization", "onnx_quant_parameters", "nodes_to_exclude"),
        }
        prepared_items = [
            item
            if isinstance(item, QuotedYamlString)
            else QuotedYamlString(str(item))
            if quote_list_items and isinstance(item, str)
            else prepare_value_for_dump(item, parent_path)
            for item in value
        ]
        return CompactList(prepared_items)
    if isinstance(value, tuple):
        prepared_items = tuple(
            prepare_value_for_dump(item, parent_path) for item in value
        )
        return str(prepared_items)
    if isinstance(value, str) and not value.strip():
        return BlankYamlValue()
    return value


def dump_yaml(value: Any) -> str:
    prepared_value = prepare_value_for_dump(value)
    return yaml.dump(
        prepared_value,
        Dumper=CompactListDumper,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=False,
    ).strip()


def build_banner(message: str, kind: str = "info") -> html.Div:
    return html.Div(
        message,
        className=f"status-banner status-{kind} reveal",
        style={
            "padding": "10px 12px",
            "borderRadius": "14px",
        },
    )


def reorder_mapping_by_keys(
    mapping: dict[str, Any],
    ordered_keys: list[str],
) -> dict[str, Any]:
    reordered_mapping: dict[str, Any] = {}
    seen_keys: set[str] = set()

    for key in ordered_keys:
        if key in mapping and key not in seen_keys:
            reordered_mapping[key] = mapping[key]
            seen_keys.add(key)

    for key, value in mapping.items():
        if key in seen_keys:
            continue
        reordered_mapping[key] = value

    return reordered_mapping


def reorder_mapping_like_template(
    mapping: dict[str, Any],
    template: dict[str, Any],
    current_path: tuple[str, ...] = (),
) -> dict[str, Any]:
    reordered_mapping: dict[str, Any] = {}

    if current_path == ("data_augmentation",):
        for key, current_value in mapping.items():
            template_value = template.get(key)
            if isinstance(current_value, dict) and isinstance(
                template_value,
                dict,
            ):
                reordered_mapping[key] = reorder_mapping_like_template(
                    current_value,
                    template_value,
                    (*current_path, str(key)),
                )
            else:
                reordered_mapping[key] = deep_copy_data(current_value)
        return reordered_mapping

    for key, template_value in template.items():
        if key not in mapping:
            continue

        current_value = mapping[key]
        if isinstance(current_value, dict) and isinstance(
            template_value,
            dict,
        ):
            reordered_mapping[key] = reorder_mapping_like_template(
                current_value,
                template_value,
                (*current_path, str(key)),
            )
        else:
            reordered_mapping[key] = deep_copy_data(current_value)

    for key, current_value in mapping.items():
        if key in reordered_mapping:
            continue
        reordered_mapping[key] = deep_copy_data(current_value)

    return reordered_mapping


def parse_uploaded_yaml(contents: str) -> dict[str, Any]:
    """Decode an uploaded data URL and require a top-level YAML mapping."""

    _, encoded_content = contents.split(",", maxsplit=1)
    decoded = base64.b64decode(encoded_content)
    parsed = yaml.safe_load(decoded.decode("utf-8")) or {}
    if not isinstance(parsed, dict):
        raise ValueError("The uploaded YAML must contain a top-level mapping.")
    return parsed


def resolve_use_case_parser_path(
    use_case: str,
    framework: str,
) -> Path | None:
    """Locate the unambiguous parser module for a use case and framework."""

    use_case_dir = ROOT_DIR / use_case
    normalized_framework = normalize_catalog_framework(framework)
    framework_dirs = ["tf", "tensorflow"]
    if normalized_framework == "pytorch":
        framework_dirs.extend(FRAMEWORK_DIR_NAMES["pytorch"])

    for framework_dir in framework_dirs:
        parser_path = (
            use_case_dir
            / framework_dir
            / "src"
            / "utils"
            / "parse_config.py"
        )
        if parser_path.is_file():
            return parser_path

    parser_paths = [
        path
        for path in use_case_dir.glob("*/src/utils/parse_config.py")
        if path.is_file()
    ]
    if len(parser_paths) == 1:
        return parser_paths[0]
    return None

@lru_cache(maxsize=None)
def discover_parser_operation_modes(
    use_case: str,
    framework: str,
) -> list[str]:
    """Read literal ``mode_choices`` from a parser without importing it."""

    parser_path = resolve_use_case_parser_path(use_case, framework)
    if parser_path is None:
        return []

    try:
        parser_tree = ast.parse(parser_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        return []

    for node in ast.walk(parser_tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == "mode_choices"
            for target in node.targets
        ):
            continue
        try:
            mode_choices = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            continue
        if isinstance(mode_choices, (list, tuple)):
            return [
                mode.strip()
                for mode in mode_choices
                if isinstance(mode, str) and mode.strip()
            ]

    return []


def validate_yaml_with_use_case_parser(
    yaml_text: str,
    use_case: str,
    framework: str,
) -> str | None:
    """Validate YAML in an isolated use-case parser subprocess.

    Returns a user-facing error message when validation fails, otherwise
    ``None``. The subprocess prevents parser imports and Hydra state from
    leaking into the UI server.
    """

    parser_path = resolve_use_case_parser_path(use_case, framework)
    if parser_path is None:
        return f"No parse_config.py was found for use case '{use_case}'."

    parser_module_name = ".".join(
        parser_path.parent.relative_to(ROOT_DIR).parts
    )

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".yaml",
            encoding="utf-8",
            delete=False,
        ) as temporary_file:
            temporary_file.write(yaml_text)
            temporary_path = Path(temporary_file.name)

        result = subprocess.run(
            [
                sys.executable,
                str(YAML_IMPORT_VALIDATOR_PATH),
                str(temporary_path),
                parser_module_name,
                str(ROOT_DIR),
            ],
            cwd=str(ROOT_DIR / use_case),
            capture_output=True,
            text=True,
            timeout=YAML_VALIDATION_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (
            "The use-case parser timed out after "
            f"{YAML_VALIDATION_TIMEOUT_SECONDS} seconds while validating "
            "the YAML file."
        )
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    if result.returncode == 0:
        return None

    validation_error_prefix = "VALIDATION_ERROR:"
    validation_error_lines = [
        line.partition(validation_error_prefix)[2].strip()
        for line in result.stderr.splitlines()
        if validation_error_prefix in line
    ]
    if validation_error_lines:
        error_detail = validation_error_lines[-1]
        return f"YAML validation failed for '{use_case}': {error_detail}"

    error_lines = [
        line.strip()
        for line in result.stderr.splitlines()
        if line.strip() and not line.strip().startswith("Traceback")
    ]
    error_detail = error_lines[-1] if error_lines else "Unknown parser error."
    return f"YAML validation failed for '{use_case}': {error_detail}"


def deep_copy_data(value: Any) -> Any:
    if contains_quoted_yaml_string(value):
        return copy.deepcopy(value)
    return yaml.safe_load(yaml.safe_dump(value, sort_keys=False))


def contains_quoted_yaml_string(value: Any) -> bool:
    if isinstance(value, QuotedYamlString):
        return True
    if isinstance(value, dict):
        return any(contains_quoted_yaml_string(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(contains_quoted_yaml_string(item) for item in value)
    return False


def merge_nested(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        merged = {key: deep_copy_data(item) for key, item in base.items()}
        for key, item in override.items():
            if key in merged:
                merged[key] = merge_nested(merged[key], item)
            else:
                merged[key] = deep_copy_data(item)
        return merged
    return deep_copy_data(override)


def prune_config_to_template(
    config: dict[str, Any],
    template_data: dict[str, Any],
    preserve_dataset_fields: bool = False,
) -> dict[str, Any]:
    """Restrict a configuration to fields supported by an operation template.

    Model source fields and selected dataset metadata are retained because
    they may be supplied by an imported configuration rather than a template.
    """

    def prune_value(
        current_value: Any,
        template_value: Any,
        current_path: tuple[str, ...] = (),
    ) -> Any:
        if isinstance(current_value, dict) and isinstance(
            template_value,
            dict,
        ):
            if current_path == ("data_augmentation",):
                # Preserve the active technique order chosen in the editor.
                return {
                    key: prune_value(
                        current_value[key],
                        template_value.get(key, current_value[key]),
                        current_path + (key,),
                    )
                    for key in current_value
                }

            pruned_value = {
                key: prune_value(
                    current_value[key],
                    template_value[key],
                    current_path + (key,),
                )
                for key in template_value
                if key in current_value
            }
            if current_path == ("dataset",):
                preserved_keys = (
                    current_value.keys()
                    if preserve_dataset_fields
                    else DATASET_CLASS_METADATA_KEYS
                )
                for key in preserved_keys:
                    if key in current_value:
                        pruned_value[key] = deep_copy_data(
                            current_value[key]
                        )
            elif current_path == ("model",):
                for key in ("model_name", "model_path"):
                    if key in current_value:
                        pruned_value[key] = deep_copy_data(
                            current_value[key]
                        )
            return pruned_value
        return current_value

    allowed_keys = set(template_data.keys())
    allowed_keys.add("operation_mode")

    pruned_config: dict[str, Any] = {}
    for key, value in config.items():
        if key not in allowed_keys:
            continue

        if key in template_data:
            pruned_config[key] = prune_value(value, template_data[key], (key,))
        else:
            pruned_config[key] = value

    return pruned_config


def prune_config_to_allowed_top_level_keys(
    config: dict[str, Any],
    allowed_top_level_keys: tuple[str, ...] | list[str] | None,
) -> dict[str, Any]:
    if not isinstance(config, dict) or not allowed_top_level_keys:
        return config

    allowed_keys = {str(key) for key in allowed_top_level_keys}
    allowed_keys.update({"operation_mode", "framework"})

    return {
        key: value
        for key, value in config.items()
        if key in allowed_keys
    }


def prune_config_to_visible_field_paths(
    config: dict[str, Any],
    visible_field_paths: tuple[str, ...] | list[str] | None,
) -> dict[str, Any]:
    """Keep only values represented by currently visible UI field paths."""

    if not isinstance(config, dict) or not visible_field_paths:
        return config

    visible_paths = {
        tuple(str(path).split("."))
        for path in visible_field_paths
        if str(path).strip()
    }
    visible_paths.update({("operation_mode",), ("framework",)})

    def has_visible_descendant(path: tuple[str, ...]) -> bool:
        return any(
            visible_path[: len(path)] == path
            for visible_path in visible_paths
        )

    def prune_value(value: Any, path: tuple[str, ...]) -> Any:
        if path in visible_paths:
            return deep_copy_data(value)
        if isinstance(value, dict):
            pruned_value: dict[str, Any] = {}
            for key, nested_value in value.items():
                child_path = path + (str(key),)
                if has_visible_descendant(child_path):
                    pruned_value[str(key)] = prune_value(
                        nested_value,
                        child_path,
                    )
            return pruned_value
        return deep_copy_data(value)

    pruned_config: dict[str, Any] = {}
    for key, value in config.items():
        path = (str(key),)
        if has_visible_descendant(path):
            pruned_config[str(key)] = prune_value(value, path)

    return pruned_config


def stringify_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return dump_yaml(value)
    return str(value)


def format_react_field_label(path_parts: tuple[str, ...]) -> str:
    exact_labels = {
        "apply_fft": "Apply FFT",
        "weightType": "WeightType",
        "activType": "ActivType",
    }
    if path_parts[-1] in exact_labels:
        return exact_labels[path_parts[-1]]
    return path_parts[-1].replace("_", " ").title()


def format_react_section_label(path_parts: tuple[str, ...]) -> str:
    return path_parts[-1].replace("_", " ").title()


def stringify_react_field_value(value: Any, field_kind: str) -> Any:
    if isinstance(value, QuotedYamlString):
        if value.source_text is not None:
            return value.source_text
        return f"{value.quote_style}{value}{value.quote_style}"
    if field_kind == "bool":
        return bool(value)
    if field_kind in {"int", "float"}:
        return value
    if field_kind in {"list", "tuple"}:
        return stringify_value(value)
    return stringify_value(value)


def inject_quantization_operating_mode_field(
    config: dict[str, Any],
    use_case: str,
    framework: str,
    selected_operating_mode: str | None = None,
) -> dict[str, Any]:
    """Normalize quantization fields to the capabilities of a use case.

    ONNX-only parameters are removed for other quantizers, while supported
    operating modes and their required defaults are injected for ONNX.
    """

    quantization_config = config.get("quantization")
    if not isinstance(quantization_config, dict):
        return config
    allowed_quantizers = QUANTIZATION_QUANTIZERS_BY_USE_CASE.get(use_case)
    if not allowed_quantizers:
        return config

    quantizer = str(quantization_config.get("quantizer", "")).strip()
    allowed_quantizer_by_name = {
        value.lower(): value for value in allowed_quantizers
    }
    quantizer = allowed_quantizer_by_name.get(
        quantizer.lower(),
        allowed_quantizers[0],
    )
    if quantizer.lower() != "onnx_quantizer":
        config["quantization"] = {
            "quantizer": quantizer,
            "quantization_type": quantization_config.get(
                "quantization_type",
                "PTQ",
            ),
            "quantization_input_type": quantization_config.get(
                "quantization_input_type",
                "uint8",
            ),
            "quantization_output_type": quantization_config.get(
                "quantization_output_type",
                "float",
            ),
            "granularity": quantization_config.get(
                "granularity",
                "per_channel",
            ),
            "optimize": quantization_config.get("optimize", False),
            "export_dir": quantization_config.get(
                "export_dir",
                "quantized_models",
            ),
        }
        return config

    if use_case == "speech_enhancement":
        quantization_config["quantizer"] = quantizer
        quantization_config["onnx_quant_parameters"] = merge_nested(
            {
                "op_types_to_quantize": [],
                "calibrate_method": "MinMax",
            },
            quantization_config.get("onnx_quant_parameters")
            if isinstance(
                quantization_config.get("onnx_quant_parameters"),
                dict,
            )
            else {},
        )
        quantization_config["onnx_extra_options"] = merge_nested(
            {"CalibMovingAverage": True},
            quantization_config.get("onnx_extra_options")
            if isinstance(
                quantization_config.get("onnx_extra_options"),
                dict,
            )
            else {},
        )
        return config

    operating_mode = (
        selected_operating_mode
        or str(quantization_config.get("operating_mode", "")).strip()
        or "default"
    )
    allowed_operating_modes = (
        ONNX_QUANTIZATION_OPERATING_MODES_BY_USE_CASE.get(
            use_case,
            ("default",),
        )
    )
    if operating_mode not in allowed_operating_modes:
        operating_mode = allowed_operating_modes[0]
    target_opset = 21

    onnx_quant_parameters = merge_nested(
        {
            "weightType": "Int8",
            "activType": "Int8",
            "calibrate_method": "MinMax",
            "ChannelZeroingThreshold": 1e-7,
            "op_types_to_quantize": [],
            "nodes_to_quantize": [],
            "nodes_to_exclude": [],
            "AdaQuant": False,
            "Qmn": False,
        },
        quantization_config.get("onnx_quant_parameters")
        if isinstance(
            quantization_config.get("onnx_quant_parameters"),
            dict,
        )
        else {},
    )
    signed_quant_types = {
        "int4": "Int4",
        "int8": "Int8",
        "int16": "Int16",
    }
    for field_name in ("weightType", "activType"):
        selected_quant_type = str(
            onnx_quant_parameters.get(field_name, "")
        ).strip().lower()
        onnx_quant_parameters[field_name] = signed_quant_types.get(
            selected_quant_type,
            "Int8",
        )
    onnx_extra_options = merge_nested(
        {
            "WeightSymmetric": True,
            "ActivationSymmetric": False,
            "QuantizeBias": True,
            "CalibMovingAverage": False,
            "weights_tensor_override": [],
            "activations_tensor_override": [],
        },
        quantization_config.get("onnx_extra_options")
        if isinstance(
            quantization_config.get("onnx_extra_options"),
            dict,
        )
        else {},
    )
    config["quantization"] = {
        "operating_mode": operating_mode,
        "quantizer": quantizer,
        "quantization_type": quantization_config.get(
            "quantization_type",
            "PTQ",
        ),
        "granularity": quantization_config.get(
            "granularity",
            "per_channel",
        ),
        "target_opset": target_opset,
        "export_dir": quantization_config.get(
            "export_dir",
            "quantized_models",
        ),
        "onnx_quant_parameters": onnx_quant_parameters,
        "onnx_extra_options": onnx_extra_options,
    }
    if operating_mode in {
        "inspection",
        "full_auto_w4w8a8",
        "full_auto_w8a8a16",
    }:
        iterative_defaults: dict[str, Any] = {"inspection_split": 1.0}
        if operating_mode.startswith("full_auto_"):
            iterative_defaults["accuracy_tolerance"] = 0.3
        config["quantization"]["iterative_quant_parameters"] = merge_nested(
            iterative_defaults,
            quantization_config.get("iterative_quant_parameters")
            if isinstance(
                quantization_config.get("iterative_quant_parameters"),
                dict,
            )
            else {},
        )
    if operating_mode == "calib_dataset_search":
        config["quantization"]["calib_dataset_search_parameters"] = (
            merge_nested(
                {
                    "flex_parameters": False,
                    "created_dataset_path": "",
                },
                quantization_config.get("calib_dataset_search_parameters")
                if isinstance(
                    quantization_config.get(
                        "calib_dataset_search_parameters"
                    ),
                    dict,
                )
                else {},
            )
        )
    return config


def build_react_form_context(
    use_case: str,
    framework: str,
    config: dict[str, Any],
    metadata: dict[str, Any],
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, str],
]:
    """Build the normalized configuration and metadata used by the React form.

    The result contains the display configuration, template configuration,
    field-option overrides, and help-text overrides for the active selection.
    """

    operation_mode = str(config.get("operation_mode", ""))
    object_detection_tf = (
        use_case == "object_detection"
        and normalize_catalog_framework(framework) == "tensorflow"
    )
    tsai_training_mode = (
        use_case in TSAI_USE_CASES
        and operation_mode in TRAINING_OPERATION_MODES
    )
    har_training_mode = (
        use_case == "human_activity_recognition"
        and operation_mode in TRAINING_OPERATION_MODES
    )
    pose_training_mode = (
        use_case == "pose_estimation"
        and is_pose_training_operation_mode(operation_mode)
    )
    editable_training_input_shape = (
        tsai_training_mode or har_training_mode
    )
    tsai_custom_model = (
        use_case in TSAI_USE_CASES
        and bool(get_config_string_value(config, ("model", "model_path")))
    )
    custom_model_without_input_shape = (
        use_case in OPTIONAL_INPUT_SHAPE_WITH_MODEL_PATH_USE_CASES
        and bool(get_config_string_value(config, ("model", "model_path")))
    )
    template_config: dict[str, Any] = {}
    if operation_mode:
        template_config, _ = prepare_template(
            use_case,
            framework,
            operation_mode,
        )
        model_type_template = find_model_type_operation_template(
            use_case,
            framework,
            operation_mode,
            get_config_string_value(config, ("model", "model_type")),
        )
        if model_type_template is not None:
            template_config = deep_copy_data(
                load_cached_yaml_file(str(model_type_template))
            )

    selected_quantization_operating_mode = get_config_string_value(
        config,
        ("quantization", "operating_mode"),
    )
    selected_model_precision = get_config_string_value(
        config,
        ("model", "model_precision"),
    )
    display_config = deep_copy_data(config)
    if (
        use_case == "image_classification"
        and normalize_catalog_framework(framework) == "tensorflow"
        and operation_mode.strip().lower() == "chain_tqe"
    ):
        template_dataset = template_config.get("dataset")
        current_dataset = display_config.get("dataset")
        if isinstance(template_dataset, dict):
            display_config["dataset"] = merge_missing_checkpoint_fields(
                current_dataset
                if isinstance(current_dataset, dict)
                else {},
                template_dataset,
            )
    if template_config and not metadata.get("custom_configuration"):
        display_config = prune_config_to_template(
            display_config,
            template_config,
            preserve_dataset_fields=bool(
                metadata.get("preserve_dataset_fields")
            ),
        )
        display_config = inject_ui_only_fields(
            display_config,
            use_case,
            framework,
        )
    display_config = inject_quantization_operating_mode_field(
        display_config,
        use_case,
        framework,
        selected_quantization_operating_mode,
    )
    display_config = inject_model_precision_field(
        display_config,
        selected_model_precision,
    )

    if template_config:
        ui_template_config = inject_ui_only_fields(
            template_config,
            use_case,
            framework,
        )
        ui_template_config = inject_model_precision_field(
            ui_template_config,
        )
        display_config = reorder_mapping_like_template(
            display_config,
            ui_template_config,
        )

    template_sections: list[str] = []
    raw_sections = metadata.get("template_sections")
    if isinstance(raw_sections, list):
        template_sections = [str(section) for section in raw_sections]

    augmentation_catalog = discover_data_augmentation_catalog(
        use_case,
        framework,
    )
    form_config = inject_data_augmentation_placeholder(
        display_config,
        augmentation_catalog,
        "data_augmentation" in template_sections
        or "data_augmentation" in display_config,
    )
    is_semantic_segmentation_tf_benchmarking = (
        use_case == "semantic_segmentation"
        and normalize_catalog_framework(framework) == "tensorflow"
        and operation_mode.strip().lower() == "benchmarking"
        and not metadata.get("custom_configuration")
    )
    if not is_semantic_segmentation_tf_benchmarking:
        checkpoint_form_config = get_checkpoint_form_config_for_context(
            use_case,
            framework,
            operation_mode,
            form_config,
        )
        form_config = merge_missing_checkpoint_fields(
            form_config,
            checkpoint_form_config,
        )
    if custom_model_without_input_shape:
        form_model = form_config.setdefault("model", {})
        if isinstance(form_model, dict):
            form_model["model_name"] = ""
            form_model["input_shape"] = ""
    active_mode_sections = (
        OBJECT_DETECTION_MODE_SECTIONS_BY_OPERATION_MODE.get(operation_mode)
    )
    if use_case == "object_detection" and active_mode_sections is not None:
        for section_name in MODE_SECTION_KEYS - active_mode_sections:
            form_config.pop(section_name, None)
    form_config = apply_object_detection_voc_dataset_schema(
        form_config,
        use_case,
        framework,
        operation_mode,
    )
    form_config = normalize_dataset_field_types(form_config)
    if (
        use_case == "image_classification"
        and operation_mode.strip().lower() == "quantization"
    ):
        form_dataset = form_config.setdefault("dataset", {})
        source_dataset = config.get("dataset")
        if not isinstance(source_dataset, dict):
            source_dataset = {}
        form_dataset["quantization_path"] = (
            form_dataset.get("quantization_path")
            or source_dataset.get("quantization_path")
            or source_dataset.get("train_path")
            or source_dataset.get("training_path")
            or form_dataset.get("train_path")
            or form_dataset.get("training_path")
            or ""
        )
        quantization_split = form_dataset.get("quantization_split")
        if quantization_split in (None, ""):
            quantization_split = source_dataset.get("quantization_split")
        form_dataset["quantization_split"] = (
            0.01 if quantization_split in (None, "") else quantization_split
        )
    if use_case == "time_series_regression":
        template_config = apply_time_series_regression_dataset_schema(
            template_config,
            operation_mode,
            display_config,
        )
        display_config = apply_time_series_regression_dataset_schema(
            display_config,
            operation_mode,
        )
        form_config = apply_time_series_regression_dataset_schema(
            form_config,
            operation_mode,
            display_config,
        )
    if use_case == "object_detection":
        form_dataset = form_config.get("dataset")
        if isinstance(form_dataset, dict):
            selected_dataset_name = str(
                form_dataset.get("dataset_name") or ""
            ).strip().lower()
            dataset_rule = get_dataset_filter_rule(use_case, framework)
            supported_dataset_names = (
                {
                    str(value).strip().lower()
                    for value in dataset_rule.get("dataset_names", ())
                }
                if dataset_rule
                else set()
            )
            if selected_dataset_name in supported_dataset_names:
                form_dataset.setdefault("dataset_subsetname", "")
    if tsai_training_mode:
        form_model = form_config.get("model")
        if isinstance(form_model, dict):
            form_model.pop("model_precision", None)

    field_specs = get_field_specs_for_context(
        use_case,
        framework,
        operation_mode,
    )
    model_catalog = get_model_catalog_for_framework(use_case, framework)
    model_presets = get_model_presets_for_framework(use_case, framework)
    current_model_type = get_config_string_value(
        display_config,
        ("model", "model_type"),
    )
    model_type_presets = (
        filter_model_presets_by_model_type(
            model_presets,
            current_model_type,
        )
        if use_case == "object_detection" and current_model_type
        else model_presets
    )
    current_model_name = get_config_string_value(
        display_config,
        ("model", "model_name"),
    )
    model_name_options = ensure_current_model_name_option(
        build_model_name_options(
            model_type_presets,
            model_catalog,
            use_case,
        ),
        display_config,
        use_case,
    )
    trainable_model_names = (
        discover_tsai_trainable_model_names(use_case)
        if use_case in TSAI_USE_CASES
        else []
    )
    normalized_model_name = current_model_name.lower()
    if normalized_model_name in trainable_model_names:
        current_model_name = normalized_model_name
        form_config.setdefault("model", {})["model_name"] = (
            current_model_name
        )
    if tsai_training_mode:
        model_name_options = [
            {"label": model_name, "value": model_name}
            for model_name in trainable_model_names
        ]
    if use_case == "time_series_regression":
        current_model_name = current_model_name.lower()
        form_config.setdefault("model", {})["model_name"] = current_model_name
        model_name_options = sorted(
            {
                str(option.get("value", "")).strip().lower()
                for option in model_name_options
                if str(option.get("value", "")).strip()
            }
        )
        model_name_options = [
            {"label": model_name, "value": model_name}
            for model_name in model_name_options
        ]
    model_specific_presets = filter_model_presets_by_model_name(
        model_type_presets,
        current_model_name,
    )
    current_pretrained_dataset_name = get_config_string_value(
        display_config,
        ("model", "pretrained_dataset_name"),
    )
    pretrained_dataset_name_options = ensure_current_select_option(
        build_pretrained_dataset_options(model_specific_presets),
        current_pretrained_dataset_name,
    )
    current_trainer_name = get_config_string_value(
        display_config,
        ("training", "trainer_name"),
    )
    trainer_name_options = ensure_current_select_option(
        build_trainer_name_options(model_presets),
        current_trainer_name,
    )
    current_dataset_name = get_config_string_value(
        display_config,
        ("dataset", "dataset_name"),
    )
    dataset_presets = filter_model_presets_by_dataset_name(
        model_specific_presets,
        current_dataset_name,
    )
    current_input_shape_value = get_config_input_shape_option_value(
        display_config
    )
    template_input_shape_value = get_config_input_shape_option_value(
        template_config
    )
    fallback_input_shape_value = (
        current_input_shape_value or template_input_shape_value
    )
    input_shape_options = build_input_shape_options(
        dataset_presets,
        framework,
    )
    if not input_shape_options:
        input_shape_options = build_input_shape_options(
            model_specific_presets,
            framework,
        )
    input_shape_options = ensure_current_select_option(
        input_shape_options,
        fallback_input_shape_value,
    )
    if (
        not metadata.get("custom_configuration")
        and not object_detection_tf
        and not editable_training_input_shape
        and not tsai_custom_model
        and not custom_model_without_input_shape
    ):
        default_input_shape = resolve_input_shape_option_value(
            fallback_input_shape_value,
            input_shape_options,
        )
        if default_input_shape:
            assign_input_shape_value(form_config, default_input_shape)
    dataset_name_options = ensure_current_select_option(
        build_dataset_options(
            model_specific_presets,
            get_supported_dataset_names_for_context(
                use_case,
                framework,
                operation_mode,
            ),
        ),
        current_dataset_name,
    )
    dataset_name_options = [
        option
        for option in dataset_name_options
        if str(option.get("value", "")).strip().lower() != "custom"
    ]
    if (
        current_dataset_name.strip().lower() == "custom"
        and not object_detection_tf
    ):
        form_config.setdefault("dataset", {})["dataset_name"] = (
            str(dataset_name_options[0].get("value", ""))
            if dataset_name_options
            else ""
        )
    current_model_precision = get_config_string_value(
        display_config,
        ("model", "model_precision"),
    )
    precision_presets = filter_model_presets_by_input_shape(
        dataset_presets,
        current_input_shape_value,
    )
    if not precision_presets:
        precision_presets = dataset_presets or model_specific_presets
    model_precision_options = (
        []
        if tsai_training_mode
        else ensure_current_select_option(
            build_model_precision_options(precision_presets),
            current_model_precision,
        )
    )
    current_dataset_format = get_config_string_value(
        display_config,
        ("dataset", "format"),
    )
    model_type_options: list[dict[str, str]] = []
    dataset_format_options: list[dict[str, str]] = []
    if use_case == "object_detection":
        model_type_options = ensure_current_select_option(
            [
                {"label": model_type, "value": model_type}
                for model_type in (
                    OBJECT_DETECTION_MODEL_TYPES_BY_FRAMEWORK.get(
                        framework,
                        (),
                    )
                )
            ],
            current_model_type,
        )
        dataset_format_names = get_dataset_formats_for_context(
            use_case,
            framework,
            current_dataset_name,
        ) or OBJECT_DETECTION_DATASET_FORMATS_BY_FRAMEWORK.get(
            framework,
            (),
        )
        dataset_format_options = [
            {"label": dataset_format, "value": dataset_format}
            for dataset_format in dataset_format_names
        ]
        compatible_dataset_formats = {
            str(option.get("value", ""))
            for option in dataset_format_options
        }
        if (
            dataset_format_options
            and not object_detection_tf
            and current_dataset_format not in compatible_dataset_formats
        ):
            form_config.setdefault("dataset", {})["format"] = str(
                dataset_format_options[0].get("value", "")
            )
    dynamic_field_options: dict[str, Any] = {
        **get_current_checkpoint_field_options(
            use_case,
            framework,
            operation_mode,
            form_config,
        ),
        "model.model_name": model_name_options,
        "model.input_shape": input_shape_options,
        "dataset.dataset_name": dataset_name_options,
        "dataset.dataset_name.__custom_mode": is_custom_dataset_name(
            current_dataset_name
        ),
        "__preset_field_paths": [],
    }
    if model_precision_options:
        dynamic_field_options["model.model_precision"] = (
            model_precision_options
        )
    if pretrained_dataset_name_options:
        dynamic_field_options["model.pretrained_dataset_name"] = (
            pretrained_dataset_name_options
        )
    if trainer_name_options:
        dynamic_field_options["training.trainer_name"] = (
            trainer_name_options
        )
    if model_type_options:
        dynamic_field_options["model.model_type"] = model_type_options
    if dataset_format_options:
        dynamic_field_options["dataset.format"] = dataset_format_options
    if use_case == "object_detection":
        dynamic_field_options["preprocessing.color_mode"] = [
            {"label": color_mode, "value": color_mode}
            for color_mode in ("grayscale", "rgb", "rgba", "bgr")
        ]
    elif use_case == "semantic_segmentation":
        dynamic_field_options["preprocessing.color_mode"] = [
            {"label": color_mode, "value": color_mode}
            for color_mode in ("grayscale", "rgb", "rgba")
        ]
        dynamic_field_options[
            "preprocessing.resizing.aspect_ratio"
        ] = [
            {"label": aspect_ratio, "value": aspect_ratio}
            for aspect_ratio in ("fit", "crop", "padding", "full_screen")
        ]
    dynamic_field_options.update(
        build_template_bound_subtree_select_options_for_context(
            use_case,
            framework,
            template_config,
            ("quantization",),
            display_config,
        )
    )
    embedded_catalog_options = build_embedded_ui_catalog_options(
        use_case,
        framework,
        operation_mode,
        form_config,
    )
    catalog_authoritative_paths = {
        "model.input_shape",
        "model.model_type",
        "model.model_precision",
        "model.pretrained_dataset_name",
        "dataset.dataset_name",
        "dataset.dataset_subsetname",
        "benchmarking.board",
    }
    if tsai_training_mode:
        catalog_authoritative_paths.add("model.model_name")
    if use_case == "time_series_regression":
        catalog_authoritative_paths.discard("dataset.dataset_name")
    for field_path, catalog_options in embedded_catalog_options.items():
        merged_options: list[dict[str, str]] = []
        existing_values: set[str] = set()
        current_options = (
            []
            if field_path in catalog_authoritative_paths
            else dynamic_field_options.get(field_path, [])
        )
        capability_first = field_path in {
            "quantization.quantizer",
            "quantization.operating_mode",
        }
        candidate_options = (
            [*current_options, *catalog_options]
            if capability_first
            else [*catalog_options, *current_options]
        )
        for option in candidate_options:
            if not isinstance(option, dict):
                continue
            option_value = str(option.get("value", ""))
            canonical_tsai_model = (
                field_path == "model.model_name"
                and use_case in TSAI_USE_CASES
                and option_value.lower() in trainable_model_names
            )
            if canonical_tsai_model:
                option_value = option_value.lower()
            option_key = (
                option_value.lower()
                if capability_first or canonical_tsai_model
                else option_value
            )
            if not option_value or option_key in existing_values:
                continue
            existing_values.add(option_key)
            merged_options.append(
                {
                    "label": (
                        option_value
                        if canonical_tsai_model
                        else str(option.get("label", option_value))
                    ),
                    "value": option_value,
                }
            )
        dynamic_field_options[field_path] = merged_options

    if use_case in {
        "hand_posture",
        "time_series_classification",
        "image_classification",
    }:
        supported_dataset_names = get_supported_dataset_names_for_context(
            use_case,
            framework,
            operation_mode,
        )
        if supported_dataset_names:
            if use_case == "image_classification":
                dynamic_field_options["dataset.dataset_name"] = (
                    build_dataset_options(
                        model_presets,
                        supported_dataset_names,
                    )
                )
            else:
                dynamic_field_options["dataset.dataset_name"] = [
                    {"label": name, "value": name}
                    for name in supported_dataset_names
                ]
    if use_case == "hand_posture":
        dynamic_field_options["model.pretrained_dataset_name"] = [
            {"label": name, "value": name}
            for name in HAND_POSTURE_PRETRAINED_DATASET_NAMES
        ]
    if object_detection_tf:
        pretrained_dataset_options = [
            {"label": name, "value": name}
            for name in OBJECT_DETECTION_TF_PRETRAINED_DATASET_NAMES
        ]
        dynamic_field_options["model.pretrained_dataset_name"] = (
            pretrained_dataset_options
        )
        form_model = form_config.setdefault("model", {})
        if isinstance(form_model, dict) and (
            form_model.get("pretrained_dataset_name")
            not in OBJECT_DETECTION_TF_PRETRAINED_DATASET_NAMES
        ):
            form_model["pretrained_dataset_name"] = (
                OBJECT_DETECTION_TF_PRETRAINED_DATASET_NAMES[0]
            )

    dynamic_field_options["preprocessing.resizing.interpolation"] = [
        {"label": interpolation, "value": interpolation}
        for interpolation in ("nearest", "bilinear")
    ]

    if use_case == "object_detection":
        dynamic_field_options["dataset.dataset_name"] = [
            option
            for option in dynamic_field_options.get(
                "dataset.dataset_name",
                [],
            )
            if str(option.get("value", "")).strip().lower()
            not in {"darknet", "darknet_yolo", "voc_yolod"}
        ]
    if use_case == "semantic_segmentation" and framework == "tensorflow":
        semantic_training_mode = (
            operation_mode in SEMANTIC_SEGMENTATION_TRAINING_MODES
        )
        supported_model_names = (
            SEMANTIC_SEGMENTATION_TRAINABLE_MODEL_NAMES
            if semantic_training_mode
            else (SEMANTIC_SEGMENTATION_PRETRAINED_MODEL_NAME,)
        )
        dynamic_field_options["model.model_name"] = [
            {"label": value, "value": value}
            for value in supported_model_names
        ]

        supported_shapes = list(
            SEMANTIC_SEGMENTATION_CHANNEL_LAST_SHAPES
        )
        if operation_mode in {"evaluation", "prediction"}:
            supported_shapes.extend(
                SEMANTIC_SEGMENTATION_CHANNEL_FIRST_SHAPES
            )
        supported_shape_values = [
            format_shape_option_value(normalize_shape_signature(shape))
            for shape in supported_shapes
        ]
        dynamic_field_options["model.input_shape"] = [
            {"label": value, "value": value}
            for value in supported_shape_values
        ]

        model_config = form_config.setdefault("model", {})
        if model_config.get("model_name") not in supported_model_names:
            model_config["model_name"] = supported_model_names[0]
        if semantic_training_mode and (
            model_config.get("model_name")
            != SEMANTIC_SEGMENTATION_PRETRAINED_MODEL_NAME
        ):
            model_config["pretrained"] = False
        current_shape = get_config_input_shape_option_value(form_config)
        if current_shape not in supported_shape_values:
            current_shape = supported_shape_values[0]
            assign_input_shape_value(form_config, current_shape)

    catalog_dataset_options = embedded_catalog_options.get(
        "dataset.dataset_name",
        [],
    )
    semantic_segmentation_tf = (
        use_case == "semantic_segmentation" and framework == "tensorflow"
    )
    if (
        catalog_dataset_options
        and not object_detection_tf
        and use_case not in {
            "hand_posture",
            "time_series_classification",
            "time_series_regression",
            "image_classification",
        }
    ):
        compatible_dataset_names = {
            str(option.get("value", ""))
            for option in catalog_dataset_options
        }
        selected_dataset_name = get_config_string_value(
            form_config,
            ("dataset", "dataset_name"),
        )
        if selected_dataset_name not in compatible_dataset_names:
            form_config.setdefault("dataset", {})["dataset_name"] = str(
                catalog_dataset_options[0].get("value", "")
            )

    catalog_subset_options = embedded_catalog_options.get(
        "dataset.dataset_subsetname",
        [],
    )
    if catalog_subset_options and not object_detection_tf:
        compatible_subset_names = {
            str(option.get("value", ""))
            for option in catalog_subset_options
            if str(option.get("value", ""))
            != EMPTY_DATASET_SUBSET_OPTION
        }
        subset_is_optional = any(
            str(option.get("value", ""))
            == EMPTY_DATASET_SUBSET_OPTION
            for option in catalog_subset_options
        )
        selected_subset_name = get_config_string_value(
            form_config,
            ("dataset", "dataset_subsetname"),
        )
        if selected_subset_name not in compatible_subset_names:
            next_subset_name = ""
            if compatible_subset_names and not subset_is_optional:
                next_subset_name = next(
                    str(option.get("value", ""))
                    for option in catalog_subset_options
                    if str(option.get("value", ""))
                    in compatible_subset_names
                )
            form_config.setdefault("dataset", {})[
                "dataset_subsetname"
            ] = next_subset_name

    catalog_pretrained_dataset_options = embedded_catalog_options.get(
        "model.pretrained_dataset_name",
        [],
    )
    if catalog_pretrained_dataset_options and not object_detection_tf:
        compatible_pretrained_dataset_names = {
            str(option.get("value", ""))
            for option in catalog_pretrained_dataset_options
        }
        selected_pretrained_dataset_name = get_config_string_value(
            form_config,
            ("model", "pretrained_dataset_name"),
        )
        if (
            selected_pretrained_dataset_name
            and selected_pretrained_dataset_name
            not in compatible_pretrained_dataset_names
        ):
            form_config.setdefault("model", {})[
                "pretrained_dataset_name"
            ] = ""

    catalog_shape_options = embedded_catalog_options.get(
        "model.input_shape",
        [],
    )
    if (
        use_case == "audio_event_detection"
        and not current_model_name.lower().startswith("yamnet")
    ):
        dynamic_field_options.pop("model.input_shape", None)
        field_specs["model.input_shape"] = {"control": "text"}
    if (
        catalog_shape_options
        and not object_detection_tf
        and not semantic_segmentation_tf
        and not editable_training_input_shape
        and not tsai_custom_model
        and not custom_model_without_input_shape
    ):
        compatible_shapes = {
            str(option.get("value", ""))
            for option in catalog_shape_options
        }
        current_shape = get_config_input_shape_option_value(form_config)
        if current_shape not in compatible_shapes:
            assign_input_shape_value(
                form_config,
                str(catalog_shape_options[0].get("value", "")),
            )

    catalog_precision_options = embedded_catalog_options.get(
        "model.model_precision",
        [],
    )
    if (
        catalog_precision_options
        and not object_detection_tf
        and not semantic_segmentation_tf
    ):
        compatible_precisions = {
            str(option.get("value", ""))
            for option in catalog_precision_options
        }
        current_precision = get_config_string_value(
            form_config,
            ("model", "model_precision"),
        )
        if (
            current_precision
            and current_precision not in compatible_precisions
        ):
            form_config.setdefault("model", {})["model_precision"] = ""

    if semantic_segmentation_tf:
        normalized_operation_mode = operation_mode.strip().lower()
        current_shape_signature = normalize_shape_signature(
            get_config_value(
                form_config,
                ("model", "input_shape"),
            )
        )
        channel_first_shape_signatures = {
            normalize_shape_signature(shape)
            for shape in SEMANTIC_SEGMENTATION_CHANNEL_FIRST_SHAPES
        }
        supports_quantized_precision = (
            normalized_operation_mode in {"benchmarking", "deployment"}
            or (
                normalized_operation_mode in {"evaluation", "prediction"}
                and current_shape_signature
                in channel_first_shape_signatures
            )
        )
        supported_precisions = (
            SEMANTIC_SEGMENTATION_TF_QUANTIZED_PRECISIONS
            if supports_quantized_precision
            else ("float32",)
        )
        dynamic_field_options["model.model_precision"] = [
            {"label": value, "value": value}
            for value in supported_precisions
        ]
        form_model = form_config.setdefault("model", {})
        if (
            isinstance(form_model, dict)
            and form_model.get("model_precision") not in supported_precisions
        ):
            form_model["model_precision"] = supported_precisions[0]

    if use_case == "image_classification":
        if (
            operation_mode.strip().lower()
            in CHECKPOINT_MODEL_PRECISION_MODES
        ):
            supported_precisions = [
                {"label": value, "value": value}
                for value in CHECKPOINT_MODEL_PRECISIONS
            ]
        else:
            supported_precisions = [
                {"label": "float32", "value": "float32"}
            ]
        dynamic_field_options["model.model_precision"] = (
            supported_precisions
        )
        form_model = form_config.setdefault("model", {})
        if isinstance(form_model, dict) and (
            form_model.get("model_precision")
            not in {option["value"] for option in supported_precisions}
        ):
            form_model["model_precision"] = supported_precisions[0]["value"]

    if editable_training_input_shape or tsai_custom_model:
        dynamic_field_options.pop("model.input_shape", None)
        field_specs["model.input_shape"] = {"control": "text"}
    if custom_model_without_input_shape:
        dynamic_field_options.pop("model.input_shape", None)
        field_specs["model.input_shape"] = {
            "control": "text",
            "required": False,
        }
    if tsai_training_mode:
        dynamic_field_options.pop("model.model_precision", None)

    if pose_training_mode:
        form_model = form_config.setdefault("model", {})
        if isinstance(form_model, dict):
            form_model["model_type"] = POSE_ESTIMATION_TRAINING_MODEL_TYPE
            form_model["model_name"] = POSE_ESTIMATION_TRAINING_MODEL_NAME
        dynamic_field_options["model.model_type"] = [
            {
                "label": POSE_ESTIMATION_TRAINING_MODEL_TYPE,
                "value": POSE_ESTIMATION_TRAINING_MODEL_TYPE,
            }
        ]
        dynamic_field_options["model.model_name"] = [
            {
                "label": POSE_ESTIMATION_TRAINING_MODEL_NAME,
                "value": POSE_ESTIMATION_TRAINING_MODEL_NAME,
            }
        ]

    if object_detection_tf:
        normalized_operation_mode = operation_mode.strip().lower()
        supported_model_types = (
            OBJECT_DETECTION_TRAINABLE_TF_MODEL_TYPES
            if normalized_operation_mode in TRAINING_OPERATION_MODES
            else OBJECT_DETECTION_MODEL_TYPES_BY_FRAMEWORK["tensorflow"]
        )
        dynamic_field_options["model.model_type"] = [
            {"label": value, "value": value}
            for value in supported_model_types
        ]
        dynamic_field_options["model.model_precision"] = [
            {"label": value, "value": value}
            for value in (
                ("float32",)
                if normalized_operation_mode
                in OBJECT_DETECTION_FLOAT32_ONLY_OPERATION_MODES
                else OBJECT_DETECTION_MODEL_PRECISIONS
            )
        ]
        dynamic_field_options["dataset.dataset_name"] = [
            {"label": value, "value": value}
            for value in DATASET_FILTER_RULES["object_detection"][
                "tensorflow"
            ]["dataset_names"]
        ]
        dynamic_field_options["dataset.format"] = [
            {"label": value, "value": value}
            for value in OBJECT_DETECTION_DATASET_FORMATS_BY_FRAMEWORK[
                "tensorflow"
            ]
        ]

    if (
        use_case == "gaze_estimation"
        and normalize_catalog_framework(framework) == "pytorch"
    ):
        normalized_operation_mode = operation_mode.strip().lower()
        model_config = form_config.setdefault("model", {})
        if not isinstance(model_config, dict):
            model_config = {}
            form_config["model"] = model_config

        supported_pretrained_datasets = (
            GAZE_ESTIMATION_PRETRAINED_DATASET_NAMES_BY_MODE.get(
                normalized_operation_mode
            )
        )
        if supported_pretrained_datasets:
            dynamic_field_options["model.pretrained_dataset_name"] = [
                {"label": value, "value": value}
                for value in supported_pretrained_datasets
            ]
            if (
                model_config.get("pretrained_dataset_name")
                not in supported_pretrained_datasets
            ):
                model_config["pretrained_dataset_name"] = (
                    supported_pretrained_datasets[0]
                )

        supported_precisions = GAZE_ESTIMATION_MODEL_PRECISIONS_BY_MODE.get(
            normalized_operation_mode
        )
        if supported_precisions:
            dynamic_field_options["model.model_precision"] = [
                {"label": value, "value": value}
                for value in supported_precisions
            ]
            if model_config.get("model_precision") not in supported_precisions:
                model_config["model_precision"] = supported_precisions[0]

    if operation_mode.strip().lower() == "deployment":
        deployment_profiles = get_deployment_hardware_profiles(
            use_case,
            framework,
        )
        if deployment_profiles:
            form_config = normalize_deployment_hardware_selection(
                form_config,
                use_case,
                framework,
            )
            deployment_config = form_config.get("deployment", {})
            hardware_setup = (
                deployment_config.get("hardware_setup", {})
                if isinstance(deployment_config, dict)
                else {}
            )
            selected_series = str(
                hardware_setup.get("serie", "")
                if isinstance(hardware_setup, dict)
                else ""
            )
            supported_series = list(
                dict.fromkeys(profile[0] for profile in deployment_profiles)
            )
            supported_boards = list(
                dict.fromkeys(
                    profile[1]
                    for profile in deployment_profiles
                    if profile[0] == selected_series
                )
            )
            dynamic_field_options[
                "deployment.hardware_setup.serie"
            ] = [
                {"label": value, "value": value}
                for value in supported_series
            ]
            dynamic_field_options[
                "deployment.hardware_setup.board"
            ] = [
                {"label": value, "value": value}
                for value in supported_boards
            ]

    field_help_overrides = {
        "model.input_shape": build_input_shape_help_text(
            current_model_name,
            input_shape_options,
        )
        or "",
        "quantization.operating_mode": (
            "ONNX quantization workflow: default, inspection, mixed-precision "
            "full auto, or calibration dataset search."
        ),
        "quantization.granularity": (
            "Quantize weights per channel or with one scale per tensor."
        ),
        "quantization.optimize": (
            "Optimize the model before TFLite per-tensor quantization."
        ),
        "quantization.target_opset": (
            "ONNX target opset. Use 21 for 4-bit or 16-bit quantization."
        ),
        "quantization.onnx_quant_parameters.weightType": (
            "Integer type used to quantize ONNX weights."
        ),
        "quantization.onnx_quant_parameters.activType": (
            "Integer type used to quantize ONNX activations."
        ),
        "quantization.onnx_quant_parameters.calibrate_method": (
            "Method used to estimate activation ranges."
        ),
        "quantization.onnx_quant_parameters.ChannelZeroingThreshold": (
            "Range: undefined, but must be a positive float. Default: "
            "1e-7. Sets the threshold value for channel zeroing; this must "
            "be a small value."
        ),
        "quantization.onnx_quant_parameters.op_types_to_quantize": (
            "Optional YAML list of ONNX operator types to quantize."
        ),
        "quantization.onnx_quant_parameters.nodes_to_quantize": (
            "Optional YAML list of ONNX node names to quantize."
        ),
        "quantization.onnx_quant_parameters.nodes_to_exclude": (
            "Optional YAML list of ONNX node names to leave unquantized."
        ),
        "quantization.iterative_quant_parameters.inspection_split": (
            "Range: ]0, 1.0] float. Default: 1.0. Keeps only a fraction of "
            "the quantization set for tensor inspection."
        ),
        "quantization.iterative_quant_parameters.accuracy_tolerance": (
            "Range: [0..100] float. Default: 0.3. Degradation accepted "
            "during the mixed-precision search loop with respect to "
            "reference performance."
        ),
        "quantization.calib_dataset_search_parameters.flex_parameters": (
            "Use permissive rather than standard calibration dataset search."
        ),
        "quantization.calib_dataset_search_parameters.created_dataset_path": (
            "Destination directory for the generated calibration dataset."
        ),
    }
    if normalize_catalog_framework(framework) != "pytorch":
        field_help_overrides["model.model_path"] = (
            "Local model file or URL. Model path and model name are mutually "
            "exclusive; setting one clears the other."
        )
    template_comments = metadata.get("template_comments")
    if not metadata.get("custom_configuration"):
        operation_mode_comments = load_operation_mode_yaml_comments(
            use_case,
            framework,
            operation_mode,
        )
        template_comments = {
            **operation_mode_comments,
            **(
                template_comments
                if isinstance(template_comments, dict)
                else {}
            ),
        }
    if isinstance(template_comments, dict):
        for field_path, comment in template_comments.items():
            normalized_comment = str(comment or "").strip()
            if not normalized_comment:
                continue
            if str(field_path) in {
                "quantization.onnx_quant_parameters.weightType",
                "quantization.onnx_quant_parameters.activType",
            }:
                normalized_comment = ", ".join(
                    value.strip()
                    for value in normalized_comment.split(",")
                    if value.strip() not in {"UInt4", "UInt8", "UInt16"}
                )
            existing_help = field_help_overrides.get(str(field_path), "")
            field_help_overrides[str(field_path)] = " ".join(
                part for part in (existing_help, normalized_comment) if part
            )

    return (
        form_config,
        field_specs,
        dynamic_field_options,
        field_help_overrides,
    )


def build_react_scalar_field_descriptor(
    path_parts: tuple[str, ...],
    value: Any,
    operation_mode_options: list[str] | None = None,
    framework_options: list[str] | None = None,
    field_specs: dict[str, Any] | None = None,
    dynamic_field_options: dict[str, Any] | None = None,
    field_help_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Describe one scalar config value as a typed React form control."""

    field_key = ".".join(path_parts)
    if path_parts[-1] == "class_names":
        value = normalize_class_names_value(value)
    field_kind = detect_kind(value)
    field_spec = get_field_spec(field_specs, field_key)
    spec_control = str(field_spec.get("control", "")).lower()
    spec_options = normalize_field_options(field_spec.get("options"))
    field_options = None
    if isinstance(dynamic_field_options, dict):
        field_options = dynamic_field_options.get(field_key)

    control = "text"
    options: list[dict[str, str]] = []
    if field_key == "framework" and framework_options:
        control = "select"
        options = [
            {
                "label": FRAMEWORK_LABELS.get(name, name.title()),
                "value": name,
            }
            for name in framework_options
        ]
    elif field_key == "operation_mode" and operation_mode_options:
        control = "select"
        options = [
            {
                "label": mode.replace("_", " ").title(),
                "value": mode,
            }
            for mode in operation_mode_options
        ]
    elif field_options is not None or spec_control == "select":
        control = "select"
        options = normalize_field_options(
            field_options if field_options is not None else spec_options
        )
    elif spec_control == "boolean" or field_kind == "bool":
        control = "boolean"
        field_kind = "bool"
    elif spec_control in {"number", "text", "textarea"}:
        control = spec_control
    elif field_kind in {"int", "float"}:
        control = "number"
    elif field_kind in {"list", "tuple"}:
        control = "textarea"

    help_text = field_spec.get("help")
    if (
        isinstance(field_help_overrides, dict)
        and field_key in field_help_overrides
    ):
        help_text = field_help_overrides[field_key]

    field_value = stringify_react_field_value(value, field_kind)
    if field_key == "model.input_shape":
        field_value = format_shape_option_value(
            normalize_shape_signature(value)
        )

    return {
        "type": "field",
        "path": field_key,
        "depth": len(path_parts),
        "label": str(
            field_spec.get("label", format_react_field_label(path_parts))
        ),
        "kind": field_kind,
        "control": control,
        "required": bool(field_spec.get("required", False)),
        "min": field_spec.get("min"),
        "max": field_spec.get("max"),
        "step": field_spec.get("step"),
        "help": str(help_text or ""),
        "fieldPath": field_key,
        "value": field_value,
        "options": [
            {
                "label": str(option.get("label", option.get("value", ""))),
                "value": str(option.get("value", "")),
            }
            for option in options
        ],
    }


def build_react_form_tree(
    config: dict[str, Any],
    parent_path: tuple[str, ...] = (),
    operation_mode_options: list[str] | None = None,
    framework_options: list[str] | None = None,
    field_specs: dict[str, Any] | None = None,
    dynamic_field_options: dict[str, Any] | None = None,
    field_help_overrides: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Recursively convert a nested configuration into React form nodes."""

    children: list[dict[str, Any]] = []
    config_items = config.items()
    if parent_path == ("dataset",):
        config_items = reorder_mapping_by_keys(
            config,
            ["dataset_name", "dataset_subsetname"],
        ).items()

    for key, value in config_items:
        current_path = parent_path + (key,)
        if should_hide_form_field(current_path):
            continue

        if isinstance(value, dict):
            nested_children = build_react_form_tree(
                value,
                current_path,
                operation_mode_options,
                framework_options,
                field_specs,
                dynamic_field_options,
                field_help_overrides,
            )
            if not nested_children and current_path != ("data_augmentation",):
                continue

            children.append(
                {
                    "type": "section",
                    "path": ".".join(current_path),
                    "depth": len(current_path),
                    "label": format_react_section_label(current_path),
                    "help": str(
                        (field_help_overrides or {}).get(
                            ".".join(current_path),
                            "",
                        )
                    ),
                    "children": nested_children,
                }
            )
            continue

        children.append(
            build_react_scalar_field_descriptor(
                current_path,
                value,
                operation_mode_options,
                framework_options,
                field_specs,
                dynamic_field_options,
                field_help_overrides,
            )
        )

    return children


def flatten_react_form_fields(
    nodes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return field nodes from a nested React form tree in display order."""

    flattened_fields: list[dict[str, Any]] = []

    for node in nodes:
        if node.get("type") == "field":
            flattened_fields.append(node)
            continue

        child_nodes = node.get("children")
        if isinstance(child_nodes, list):
            flattened_fields.extend(flatten_react_form_fields(child_nodes))

    return flattened_fields


def build_react_public_payload(editor_state: dict[str, Any]) -> dict[str, Any]:
    """Project internal editor state onto the JSON contract used by React."""

    return {
        "useCase": editor_state["use_case"],
        "customConfiguration": bool(
            editor_state["metadata"].get("custom_configuration")
        ),
        "augmentationOptions": build_react_augmentation_options(
            editor_state["use_case"],
            editor_state["framework"],
            editor_state["form_config"],
        ),
        "framework": editor_state["framework"],
        "operationMode": editor_state["operation_mode"],
        "useCases": editor_state["use_case_options"],
        "frameworks": editor_state["framework_options"],
        "operationModes": editor_state["operation_mode_options_public"],
        "sections": editor_state["sections"],
        "filenameSuggestion": editor_state["filename_suggestion"],
        "loadedFilename": editor_state["metadata"].get("loaded_filename", ""),
    }


def extract_active_react_augmentation_names(
    form_values: dict[str, Any] | None,
) -> list[str]:
    """Extract ordered augmentation technique names from dotted form paths."""

    if not isinstance(form_values, dict):
        return []

    active_names: list[str] = []
    seen_names: set[str] = set()
    prefix = "data_augmentation."

    for field_path in form_values:
        if not isinstance(field_path, str) or not field_path.startswith(prefix):
            continue

        technique_name = field_path[len(prefix) :].split(".", 1)[0].strip()
        if not technique_name or technique_name in seen_names:
            continue

        seen_names.add(technique_name)
        active_names.append(technique_name)

    return active_names


def coerce_form_value_scalar(raw_value: Any) -> Any:
    """Coerce text form values to YAML scalar types when unambiguous."""

    if not isinstance(raw_value, str):
        return raw_value

    text = raw_value.strip()
    if text == "":
        return text

    lowered = text.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered in ("null", "none"):
        return None

    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass

    return raw_value


def preserve_quantization_scalar_style(
    raw_value: Any,
    field_path: str | None,
) -> Any:
    """Retain explicit quote style for quantization scalar overrides."""

    if (
        not isinstance(raw_value, str)
        or not field_path
        or not field_path.startswith("quantization.")
    ):
        return None

    text = raw_value.strip()
    if (
        len(text) < 2
        or text[0] not in {"'", '"'}
        or text[-1] != text[0]
    ):
        return None

    try:
        parsed_value = yaml.safe_load(text)
    except yaml.YAMLError:
        return None
    if not isinstance(parsed_value, str):
        return None
    return QuotedYamlString(parsed_value, text[0], text)


def apply_yaml_scalar_styles(
    value: Any,
    node: yaml.nodes.Node,
) -> Any:
    """Recursively attach YAML scalar quote styles to parsed values."""

    if (
        isinstance(node, yaml.nodes.ScalarNode)
        and isinstance(value, str)
        and node.style in {"'", '"'}
    ):
        return QuotedYamlString(value, node.style)
    if isinstance(node, yaml.nodes.SequenceNode) and isinstance(value, list):
        return [
            apply_yaml_scalar_styles(item, item_node)
            for item, item_node in zip(value, node.value)
        ]
    if isinstance(node, yaml.nodes.MappingNode) and isinstance(value, dict):
        return {
            key: apply_yaml_scalar_styles(item, item_node)
            for (key, item), (_, item_node) in zip(
                value.items(),
                node.value,
            )
        }
    return value


def preserve_quantization_collection_styles(
    raw_value: Any,
    field_path: str | None,
) -> Any:
    """Parse quantization collections while retaining nested quote styles."""

    if (
        not isinstance(raw_value, str)
        or not field_path
        or not field_path.startswith("quantization.")
    ):
        return None

    try:
        parsed_value = yaml.safe_load(raw_value)
        parsed_node = yaml.compose(raw_value)
    except yaml.YAMLError:
        return None
    if parsed_node is None or not isinstance(parsed_value, (list, dict)):
        return None
    return apply_yaml_scalar_styles(parsed_value, parsed_node)


def build_augmentation_technique_seed(
    form_values: dict[str, Any] | None,
    technique_name: str,
    catalog_default: Any,
) -> Any:
    """Merge active augmentation form values into their catalog defaults."""

    prefix = f"data_augmentation.{technique_name}."
    sub_entries = {
        field_path[len(prefix):]: raw_value
        for field_path, raw_value in (form_values or {}).items()
        if isinstance(field_path, str) and field_path.startswith(prefix)
    }

    if not sub_entries:
        # Scalar technique (no nested parameters) or empty technique: keep the
        # catalog default when available, otherwise fall back to the exact
        # value present in the form so the technique still appears.
        exact_key = f"data_augmentation.{technique_name}"
        catalog_is_populated_dict = (
            isinstance(catalog_default, dict) and bool(catalog_default)
        )
        if (
            isinstance(form_values, dict)
            and exact_key in form_values
            and not catalog_is_populated_dict
        ):
            return coerce_form_value_scalar(form_values[exact_key])
        return deep_copy_data(catalog_default)

    # Start from the typed catalog default so known parameters keep their type,
    # then ensure every parameter present in the form is represented so it
    # produces an editable field (and therefore survives config pruning).
    seed: dict[str, Any] = (
        deep_copy_data(catalog_default)
        if isinstance(catalog_default, dict)
        else {}
    )
    for remainder, raw_value in sub_entries.items():
        parts = remainder.split(".")
        cursor = seed
        for part in parts[:-1]:
            nested = cursor.get(part)
            if not isinstance(nested, dict):
                nested = {}
                cursor[part] = nested
            cursor = nested
        leaf = parts[-1]
        if leaf not in cursor:
            cursor[leaf] = coerce_form_value_scalar(raw_value)

    return seed


def build_react_config_seed_from_form_values(
    use_case: str,
    framework: str,
    operation_mode: str,
    form_values: dict[str, Any] | None,
    use_destination_template_defaults: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    seed_config, seed_metadata = prepare_template(
        use_case,
        framework,
        operation_mode,
    )
    if isinstance(form_values, dict):
        quantizer_path = "quantization.quantizer"
        if quantizer_path in form_values:
            assign_nested_value(
                seed_config,
                quantizer_path,
                coerce_form_value_scalar(form_values[quantizer_path]),
            )

        operating_mode_path = "quantization.operating_mode"
        is_dynamic_quantization_use_case = (
            use_case in QUANTIZATION_QUANTIZERS_BY_USE_CASE
        )
        selected_quantizer = get_config_string_value(
            seed_config,
            ("quantization", "quantizer"),
        )
        should_keep_operating_mode = (
            not is_dynamic_quantization_use_case
            or selected_quantizer.lower() == "onnx_quantizer"
        )
        if (
            should_keep_operating_mode
            and operating_mode_path in form_values
        ):
            assign_nested_value(
                seed_config,
                operating_mode_path,
                coerce_form_value_scalar(
                    form_values[operating_mode_path]
                ),
            )
        elif is_dynamic_quantization_use_case:
            quantization_config = seed_config.get("quantization")
            if isinstance(quantization_config, dict):
                quantization_config.pop("operating_mode", None)
    dataset_config = seed_config.get("dataset")
    if isinstance(dataset_config, dict) and isinstance(form_values, dict):
        template_dataset_keys = set(dataset_config)
        if (
            use_case == "image_classification"
            and operation_mode.strip().lower() == "quantization"
        ):
            if not str(dataset_config.get("quantization_path") or "").strip():
                dataset_config["quantization_path"] = (
                    form_values.get("dataset.quantization_path")
                    or form_values.get("dataset.train_path")
                    or form_values.get("dataset.training_path")
                    or dataset_config.get("train_path")
                    or dataset_config.get("training_path")
                    or ""
                )
            if dataset_config.get("quantization_split") in (None, ""):
                dataset_config["quantization_split"] = (
                    form_values.get("dataset.quantization_split")
                    if form_values.get("dataset.quantization_split")
                    not in (None, "")
                    else 0.01
                )
        if not use_destination_template_defaults:
            for dataset_key in list(dataset_config):
                field_path = f"dataset.{dataset_key}"
                if not any(
                    submitted_path == field_path
                    or submitted_path.startswith(f"{field_path}.")
                    for submitted_path in form_values
                ):
                    dataset_config.pop(dataset_key, None)
        submitted_dataset_paths = [
            str(field_path)
            for field_path in form_values
            if str(field_path).startswith("dataset.")
            and (
                not use_destination_template_defaults
                or str(field_path).split(".", maxsplit=2)[1]
                in template_dataset_keys
            )
        ]
        for field_path in submitted_dataset_paths:
            reference_value = get_config_value(
                seed_config,
                tuple(field_path.split(".")),
            )
            field_kind = detect_kind(reference_value)
            try:
                parsed_value = parse_field_value(
                    field_kind,
                    form_values[field_path],
                    field_path,
                )
            except (TypeError, ValueError, yaml.YAMLError):
                parsed_value = reference_value
            assign_nested_value(
                seed_config,
                field_path,
                parsed_value,
            )
        seed_metadata["preserve_dataset_fields"] = (
            not use_destination_template_defaults
            and any(
                field_path.split(".", maxsplit=2)[1]
                not in template_dataset_keys
                for field_path in submitted_dataset_paths
            )
        )
    elif isinstance(dataset_config, dict):
        dataset_config.pop("class_names", None)
        dataset_config.pop("classes_file_path", None)
    if not isinstance(form_values, dict) or "class_names" not in form_values:
        seed_config.pop("class_names", None)
    if not isinstance(form_values, dict) or (
        "classes_file_path" not in form_values
    ):
        seed_config.pop("classes_file_path", None)

    if isinstance(form_values, dict) and not use_destination_template_defaults:
        seed_config = apply_checkpoint_form_values(
            seed_config,
            form_values,
            use_case,
            framework,
            operation_mode,
        )

    active_augmentation_names = extract_active_react_augmentation_names(
        form_values
    )
    if not active_augmentation_names:
        if (
            isinstance(form_values, dict)
            and "data_augmentation" in seed_config
        ):
            next_config = deep_copy_data(seed_config)
            next_config["data_augmentation"] = {}
            return next_config, seed_metadata
        return seed_config, seed_metadata

    next_config = deep_copy_data(seed_config)
    augmentation_catalog = discover_data_augmentation_catalog(
        use_case,
        framework,
    )
    next_config["data_augmentation"] = {
        technique_name: build_augmentation_technique_seed(
            form_values,
            technique_name,
            augmentation_catalog.get(technique_name, {}),
        )
        for technique_name in active_augmentation_names
    }
    return next_config, seed_metadata


def build_react_editor_state(
    use_case: str,
    framework: str,
    operation_mode: str,
    config_override: dict[str, Any] | None = None,
    metadata_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    use_case_options = get_supported_use_cases()
    framework_names = discover_frameworks_for_use_case(use_case)
    operation_mode_names = get_available_operation_modes(use_case, framework)

    if config_override is None:
        config, metadata = prepare_template(
            use_case,
            framework,
            operation_mode,
        )
    else:
        config = deep_copy_data(config_override)
        metadata = (
            deep_copy_data(metadata_override)
            if isinstance(metadata_override, dict)
            else {
                "framework_note": "",
                "base_template": "",
                "mode_template": "",
                "template_sections": [],
            }
        )

    config = normalize_pose_training_model_selection(
        config,
        use_case,
        operation_mode,
    )
    config = normalize_custom_model_input_shape(config, use_case)
    config = inject_ui_only_fields(config, use_case, framework)
    config = normalize_config_input_shape_selection(
        config,
        use_case,
        framework,
    )
    if use_case == "object_detection":
        config["operation_mode"] = operation_mode
    metadata["available_operation_modes"] = operation_mode_names
    metadata["available_frameworks"] = framework_names

    (
        form_config,
        field_specs,
        dynamic_field_options,
        field_help_overrides,
    ) = build_react_form_context(
        use_case,
        framework,
        config,
        metadata,
    )

    sections = build_react_form_tree(
        form_config,
        operation_mode_options=operation_mode_names,
        framework_options=framework_names,
        field_specs=field_specs,
        dynamic_field_options=dynamic_field_options,
        field_help_overrides=field_help_overrides,
    )

    filename_suggestion = build_download_filename(
        use_case,
        framework,
        apply_framework_config(
            deep_copy_data(form_config),
            framework,
            use_case,
        ),
        metadata,
    )

    return {
        "use_case": use_case,
        "framework": framework,
        "operation_mode": operation_mode,
        "use_case_options": [
            {
                "label": option.replace("_", " ").title(),
                "value": option,
            }
            for option in use_case_options
        ],
        "framework_options": [
            {
                "label": FRAMEWORK_LABELS.get(option, option.title()),
                "value": option,
            }
            for option in framework_names
        ],
        "operation_mode_options_public": [
            {
                "label": option.replace("_", " ").title(),
                "value": option,
            }
            for option in operation_mode_names
        ],
        "form_config": form_config,
        "metadata": metadata,
        "sections": sections,
        "filename_suggestion": filename_suggestion,
    }


def resolve_react_editor_selection(
    use_case: str | None,
    framework: str | None,
    operation_mode: str | None,
) -> tuple[str, str, str] | None:
    """Resolve a valid use-case, framework, and operation-mode selection.

    Invalid or missing values fall back to preferred defaults and then to the
    first available option. ``None`` is returned when no valid selection exists.
    """

    supported_use_cases = get_supported_use_cases()
    if not supported_use_cases:
        return None

    default_use_case = "image_classification"
    resolved_use_case = use_case if use_case in supported_use_cases else (
        default_use_case
        if default_use_case in supported_use_cases
        else supported_use_cases[0]
    )
    framework_names = discover_frameworks_for_use_case(resolved_use_case)
    if not framework_names:
        return None

    default_framework = "tensorflow"
    resolved_framework = framework if framework in framework_names else (
        default_framework
        if default_framework in framework_names
        else framework_names[0]
    )
    operation_mode_names = get_available_operation_modes(
        resolved_use_case,
        resolved_framework,
    )
    if not operation_mode_names:
        return None

    default_operation_mode = "chain_tqeb"
    resolved_operation_mode = operation_mode if operation_mode in operation_mode_names else (
        default_operation_mode
        if default_operation_mode in operation_mode_names
        else resolve_default_operation_mode(
            resolved_use_case,
            resolved_framework,
            operation_mode_names,
        )
    )
    if not resolved_operation_mode:
        return None

    return (
        resolved_use_case,
        resolved_framework,
        resolved_operation_mode,
    )


def resolve_react_current_config(
    use_case: str,
    framework: str,
    operation_mode: str,
    form_values: dict[str, Any] | None,
    metadata_override: dict[str, Any] | None = None,
    imported_config: dict[str, Any] | None = None,
    preserve_imported_config: bool = False,
    use_destination_template_defaults: bool = False,
) -> tuple[dict[str, Any] | None, list[str], dict[str, Any]]:
    """Resolve form values or imported YAML into a launchable configuration.

    Returns the sanitized configuration, validation errors, and the rebuilt
    editor state for the selected destination template.
    """

    if preserve_imported_config and isinstance(imported_config, dict):
        config_seed = deep_copy_data(imported_config)
        seed_metadata = {
            "framework_note": "",
            "base_template": "",
            "custom_configuration": True,
            "mode_template": "",
            "template_sections": sorted(config_seed.keys()),
        }
    else:
        config_seed, seed_metadata = build_react_config_seed_from_form_values(
            use_case,
            framework,
            operation_mode,
            form_values,
            use_destination_template_defaults,
        )
    editor_state = build_react_editor_state(
        use_case,
        framework,
        operation_mode,
        config_override=config_seed,
        metadata_override=(
            metadata_override
            if isinstance(metadata_override, dict)
            else seed_metadata
        ),
    )
    field_nodes = flatten_react_form_fields(editor_state["sections"])
    values: list[Any] = []
    ids: list[dict[str, str]] = []

    for field_node in field_nodes:
        field_path = str(field_node.get("path", ""))
        if not field_path:
            continue
        ids.append(
            {
                "path": field_path,
                "kind": str(field_node.get("kind", "string")),
            }
        )
        if isinstance(form_values, dict) and field_path in form_values:
            values.append(form_values[field_path])
        else:
            values.append(field_node.get("value"))

    config, errors = build_config_from_fields(
        values,
        ids,
        editor_state["form_config"],
    )
    if not preserve_imported_config:
        config = normalize_object_detection_dataset_subset(
            config,
            use_case,
            framework,
        )
        errors.extend(
            validate_dataset_filter_selection(
                config,
                use_case,
                framework,
            )
        )
    if errors:
        return None, errors, editor_state["metadata"]

    if not preserve_imported_config:
        config = apply_framework_config(config, framework, use_case)
        config = normalize_config_input_shape_selection(
            config,
            use_case,
            framework,
        )
    if "general" in config and "operation_mode" in config:
        config = {
            **{"general": config["general"]},
            **{"operation_mode": config["operation_mode"]},
            **{
                key: value
                for key, value in config.items()
                if key not in {"general", "operation_mode"}
            },
        }
    if not preserve_imported_config:
        config = sanitize_config_for_operation_template(
            config,
            use_case,
            framework,
            preserve_dataset_fields=bool(
                editor_state["metadata"].get(
                    "preserve_dataset_fields"
                )
            ),
        )
        config = restore_dataset_class_metadata_from_preset(
            config,
            use_case,
            framework,
            operation_mode,
        )
    else:
        config.pop("framework", None)
        template_config, _ = prepare_template(
            use_case,
            framework,
            operation_mode,
        )
        config = reorder_mapping_like_template(config, template_config)
    config = normalize_model_source(config)
    return config, [], editor_state["metadata"]


def detect_kind(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int) and not isinstance(value, bool):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, list):
        return "list"
    if isinstance(value, tuple) or parse_tuple_literal(value) is not None:
        return "tuple"
    if value is None:
        return "null"
    return "string"


def should_render_unit_interval_control(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return 0 <= float(value) <= 1


def should_hide_form_field(path_parts: tuple[str, ...]) -> bool:
    return ".".join(path_parts) in HIDDEN_FORM_PATHS


def merge_field_spec_maps(
    base_specs: dict[str, Any],
    override_specs: dict[str, Any],
) -> dict[str, Any]:
    merged_specs = {
        key: deep_copy_data(value) for key, value in base_specs.items()
    }

    for key, value in override_specs.items():
        if (
            key in merged_specs
            and isinstance(merged_specs[key], dict)
            and isinstance(value, dict)
        ):
            merged_specs[key] = merge_nested(merged_specs[key], value)
        else:
            merged_specs[key] = deep_copy_data(value)

    return merged_specs


def get_model_catalog_for_framework(
    use_case: str | None,
    framework: str | None,
) -> list[dict[str, Any]]:
    """Return external model catalog entries when that source is configured."""

    del use_case, framework
    return []


def model_catalog_entry_matches(
    catalog_entry: dict[str, Any],
    preset: dict[str, Any],
) -> bool:
    family_name = str(preset.get("family", "")).strip()
    model_name = str(preset.get("model_name", "")).strip()

    if family_name and family_name in catalog_entry.get("families", set()):
        return True
    if model_name and model_name in catalog_entry.get("model_names", set()):
        return True

    model_prefixes = catalog_entry.get("model_prefixes", set())
    return any(model_name.startswith(prefix) for prefix in model_prefixes)


def get_field_specs_for_context(
    use_case: str | None,
    framework: str | None,
    operation_mode: str | None,
) -> dict[str, Any]:
    del framework, operation_mode
    field_specs: dict[str, Any] = {
        "model.model_precision": {
            "control": "select",
            "required": False,
            "help": (
                "Select a compatible value "
                "to add model_precision to the generated YAML."
            ),
        }
    }
    if use_case == "audio_event_detection":
        field_specs.update(
            {
                "feature_extraction.overlap": {
                    "control": "number",
                    "min": 0.0,
                    "max": 0.5,
                    "step": 0.01,
                },
                "preprocessing.overlap": {
                    "control": "number",
                    "min": 0.0,
                    "max": 0.5,
                    "step": 0.01,
                },
                "feature_extraction.norm": {
                    "control": "select",
                    "options": [
                        {"label": "None", "value": "None"},
                        {"label": "slaney", "value": "slaney"},
                    ],
                },
                "preprocessing.norm": {
                    "control": "select",
                    "options": [
                        {"label": "None", "value": "None"},
                        {"label": "slaney", "value": "slaney"},
                    ],
                },
                "training.resume_training": {"control": "boolean"},
            }
        )
    return field_specs


def get_field_spec(
    field_specs: dict[str, Any] | None,
    field_key: str,
) -> dict[str, Any]:
    if not isinstance(field_specs, dict):
        return {}

    spec = field_specs.get(field_key, {})
    return spec if isinstance(spec, dict) else {}


def normalize_field_options(
    options: list[Any] | None,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for option in options or []:
        if isinstance(option, dict):
            label = option.get("label", option.get("value", ""))
            value = option.get("value", label)
            normalized.append({"label": str(label), "value": value})
        else:
            normalized.append({"label": str(option), "value": option})
    return normalized


def normalize_shape_signature(value: Any) -> tuple[str, ...]:
    if isinstance(value, list):
        return tuple(str(item) for item in value)
    if isinstance(value, tuple):
        return tuple(str(item) for item in value)

    parsed_sequence = parse_sequence_literal(value)
    if parsed_sequence is not None:
        return tuple(str(item) for item in parsed_sequence)

    if value in (None, ""):
        return ()
    return (str(value),)


def infer_model_precision_from_identity(*identity_parts: Any) -> str:
    """Infer the precision suffix encoded in a checkpoint identifier."""

    for identity_part in identity_parts:
        identity = Path(str(identity_part or "")).stem.lower()
        match = re.search(
            r"_(float(?:16|32)|int8|w\d+(?:w\d+)?a\d+(?:_[a-z0-9]+)*)$",
            identity,
        )
        if match:
            return match.group(1)
    return ""


def format_shape_label(value: Any) -> str:
    shape_signature = normalize_shape_signature(value)
    return "x".join(shape_signature) if shape_signature else "unknown"


def infer_input_shape_from_model_identity(
    framework: str,
    *identity_values: Any,
) -> tuple[int, int, int] | None:
    """Infer an input shape from dimensions encoded in model identifiers."""

    for identity_value in identity_values:
        normalized_identity = str(identity_value or "").replace("\\", "/")
        shape_matches = re.findall(
            r"(?:^|_)(\d{1,4})x(\d{1,4})x(\d{1,4})(?=_|[./]|$)",
            normalized_identity,
            flags=re.IGNORECASE,
        )
        if shape_matches:
            return tuple(int(dimension) for dimension in shape_matches[-1])

        resolution_matches = re.findall(
            r"_(\d{2,4})(?=(?:_(?:fft|tfs))?(?:_|[./]|$))",
            normalized_identity,
            flags=re.IGNORECASE,
        )
        if not resolution_matches:
            continue

        resolution = int(resolution_matches[-1])
        if normalize_catalog_framework(framework) == "pytorch":
            return (3, resolution, resolution)
        return (resolution, resolution, 3)

    return None


def extract_model_preset_patch(config: dict[str, Any]) -> dict[str, Any]:
    """Copy the top-level sections allowed to participate in a model preset."""

    patch: dict[str, Any] = {}
    for key in MODEL_PRESET_TOP_LEVEL_KEYS:
        if key in config:
            patch[key] = deep_copy_data(config[key])

    return patch


def infer_framework_from_services_config(
    config: dict[str, Any],
    config_path: Path,
) -> str:
    model_config = config.get("model")
    if isinstance(model_config, dict):
        model_framework = normalize_catalog_framework(
            model_config.get("framework")
        )
        if model_framework in {"pytorch", "tensorflow"}:
            return model_framework

    normalized_path = str(config_path).replace("\\", "/").lower()
    if (
        "/config_file_examples_pt/" in normalized_path
        or "_pt/" in normalized_path
        or normalized_path.endswith("_pt")
        or normalized_path.endswith("_onnx_config.yaml")
    ):
        return "pytorch"
    return "tensorflow"


def get_services_use_case_dirs(use_case: str) -> list[Path]:
    candidates = [ROOT_DIR / use_case]
    return [path for path in dedupe_paths(candidates) if path.exists()]


def get_services_config_example_dirs(use_case: str) -> list[Path]:
    use_case_dir = get_use_case_dir(use_case)
    candidates = [
        use_case_dir / "config_file_examples",
        use_case_dir / "config_file_examples_pt",
    ]
    config_examples_dir = use_case_dir / "config_file_examples"
    for directory_names in FRAMEWORK_DIR_NAMES.values():
        for directory_name in directory_names:
            candidates.append(config_examples_dir / directory_name)
    return [path for path in dedupe_paths(candidates) if path.is_dir()]


def should_skip_services_config(config_path: Path) -> bool:
    if config_path.name in SERVICES_CONFIG_SKIP_FILENAMES:
        return True
    return any(
        part in SERVICES_CONFIG_SKIP_DIRS for part in config_path.parts
    )


def make_relative_config_path(config_path: Path) -> str:
    try:
        return config_path.relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return config_path.as_posix()


def iter_services_model_configs(
    use_case: str,
):
    """Yield model-bearing operation examples for a services use case."""

    for config_dir in get_services_config_example_dirs(use_case):
        for config_path in sorted(config_dir.rglob("*.yaml")):
            if should_skip_services_config(config_path):
                continue
            config = load_cached_yaml_file(str(config_path))
            if not isinstance(config.get("model"), dict):
                continue
            if not str(config.get("operation_mode", "")).strip():
                continue
            yield config_path, config


@lru_cache(maxsize=None)
def load_model_presets_for_use_case(use_case: str) -> list[dict[str, Any]]:
    """Build reusable model presets from catalog rows and YAML examples."""

    presets: list[dict[str, Any]] = []

    def append_preset(
        config: dict[str, Any],
        operation_mode: Any,
        framework: Any,
        model_name: Any,
        model_precision: Any,
        dataset_name: Any,
        input_shape: Any,
        relative_path: str,
        source: str,
    ) -> None:
        operation_mode_text = str(
            operation_mode or config.get("operation_mode") or ""
        ).strip()
        model_config = config.get("model")
        if not operation_mode_text or not isinstance(model_config, dict):
            return

        model_name_text = str(
            model_name
            or model_config.get("model_name")
            or model_config.get("model_type")
            or ""
        ).strip()
        model_type_text = str(
            model_config.get("model_type") or ""
        ).strip()
        pretrained_dataset_name_text = str(
            model_config.get("pretrained_dataset_name") or ""
        ).strip()
        training_config = config.get("training")
        trainer_name_text = ""
        if isinstance(training_config, dict):
            trainer_name_text = str(
                training_config.get("trainer_name") or ""
            ).strip()
        if not model_name_text:
            return

        model_precision_text = str(
            model_precision
            or model_config.get("model_precision")
            or infer_model_precision_from_identity(
                relative_path,
                model_config.get("model_path"),
            )
        ).strip()

        dataset_config = config.get("dataset")
        dataset_name_text = str(dataset_name or "").strip().lower()
        if not dataset_name_text and isinstance(dataset_config, dict):
            dataset_name_text = str(
                dataset_config.get("dataset_name", "")
            ).strip().lower()

        framework_text = normalize_catalog_framework(
            framework or model_config.get("framework")
        )
        forced_frameworks = FRAMEWORKS_BY_USE_CASE.get(use_case)
        if forced_frameworks:
            framework_text = forced_frameworks[0]
        input_shape_value = input_shape or model_config.get("input_shape")
        if input_shape_value in (None, "", [], {}):
            input_shape_value = infer_input_shape_from_model_identity(
                framework_text,
                model_name_text,
                model_config.get("model_path"),
                relative_path,
            )
        shape_label = format_shape_label(input_shape_value)
        family_name = relative_path.split("/", 1)[0] if relative_path else ""
        label_parts = [model_name_text]
        if dataset_name_text:
            label_parts.append(dataset_name_text)
        if shape_label != "unknown":
            label_parts.append(shape_label)
        if model_precision_text:
            label_parts.append(model_precision_text)
        label_parts.append(operation_mode_text)

        preset_config = config
        if model_precision_text and model_config.get("model_precision") in (
            None,
            "",
        ):
            preset_config = deep_copy_data(config)
            preset_config.setdefault("model", {})["model_precision"] = (
                model_precision_text
            )

        presets.append(
            {
                "id": relative_path,
                "label": " | ".join(label_parts),
                "framework": framework_text,
                "operation_mode": operation_mode_text,
                "dataset_name": dataset_name_text,
                "model_name": model_name_text,
                "model_precision": model_precision_text,
                "model_type": model_type_text,
                "pretrained_dataset_name": pretrained_dataset_name_text,
                "trainer_name": trainer_name_text,
                "input_shape": normalize_shape_signature(input_shape_value),
                "family": family_name,
                "config_path": relative_path,
                "source": source,
                "checkpoint_config": (
                    preset_config
                    if source == "catalog"
                    else None
                ),
                "patch": extract_model_preset_patch(preset_config),
            }
        )

    rows = require_catalog_db().list_checkpoint_configs(
        use_case=use_case,
        limit=10000,
    )

    for row in rows:
        config = row.get("yaml_content")
        if not isinstance(config, dict):
            continue
        row_class_names = normalize_class_names_value(
            row.get("class_names")
        )
        dataset_config = config.get("dataset")
        if (
            row_class_names not in (None, "", [], {})
            and isinstance(dataset_config, dict)
            and dataset_config.get("class_names") in (None, "", [], {})
            and dataset_config.get("classes_file_path")
            in (None, "", [], {})
        ):
            config = deep_copy_data(config)
            config["dataset"]["class_names"] = deep_copy_data(
                row_class_names
            )

        append_preset(
            config=config,
            operation_mode=row.get("operation_mode"),
            framework=row.get("framework"),
            model_name=row.get("model_name")
            or "",
            model_precision=row.get("model_precision"),
            dataset_name=row.get("dataset_name"),
            input_shape=row.get("input_shape"),
            relative_path=str(
                row.get("relative_path") or row.get("filename") or ""
            ),
            source="catalog",
        )

    for config_path, config in iter_services_model_configs(use_case):
        append_preset(
            config=config,
            operation_mode=config.get("operation_mode"),
            framework=infer_framework_from_services_config(
                config,
                config_path,
            ),
            model_name="",
            model_precision=None,
            dataset_name=None,
            input_shape=None,
            relative_path=make_relative_config_path(config_path),
            source="services",
        )

    deduped_presets: dict[tuple[Any, ...], dict[str, Any]] = {}
    for preset in presets:
        dedupe_key = (
            preset.get("framework"),
            preset.get("operation_mode"),
            preset.get("model_name"),
            preset.get("model_precision"),
            preset.get("dataset_name"),
            preset.get("input_shape"),
            preset.get("config_path"),
        )
        deduped_presets.setdefault(dedupe_key, preset)

    return list(deduped_presets.values())


def get_model_presets_for_context(
    use_case: str | None,
    framework: str | None,
    operation_mode: str | None,
) -> list[dict[str, Any]]:
    if not use_case or not framework or not operation_mode:
        return []

    matching_presets = [
        preset
        for preset in load_model_presets_for_use_case(use_case)
        if preset.get("framework") == framework
        and preset.get("operation_mode") == operation_mode
    ]
    return sorted(
        matching_presets,
        key=lambda preset: str(preset.get("label", "")),
    )


def get_catalog_presets_for_context(
    use_case: str | None,
    framework: str | None,
    operation_mode: str | None,
) -> list[dict[str, Any]]:
    return [
        preset
        for preset in get_model_presets_for_context(
            use_case,
            framework,
            operation_mode,
        )
        if preset.get("source") == "catalog"
    ]


def merge_missing_checkpoint_fields(
    target: dict[str, Any],
    checkpoint_config: dict[str, Any],
) -> dict[str, Any]:
    merged = deep_copy_data(target)
    for key, checkpoint_value in checkpoint_config.items():
        if key not in merged:
            merged[key] = deep_copy_data(checkpoint_value)
            continue
        if isinstance(merged[key], dict) and isinstance(
            checkpoint_value,
            dict,
        ):
            merged[key] = merge_missing_checkpoint_fields(
                merged[key],
                checkpoint_value,
            )
    return merged


def normalize_dataset_field_types(
    config: dict[str, Any],
) -> dict[str, Any]:
    dataset_config = config.get("dataset")
    if not isinstance(dataset_config, dict):
        return config

    normalized_config = deep_copy_data(config)
    normalized_dataset = normalized_config["dataset"]
    for field_name in ("download_data", "exclude_unlabeled"):
        value = normalized_dataset.get(field_name)
        if isinstance(value, str) and value.strip().lower() in {
            "true",
            "false",
        }:
            normalized_dataset[field_name] = (
                value.strip().lower() == "true"
            )

    for field_name in ("max_gt", "num_workers"):
        value = normalized_dataset.get(field_name)
        if isinstance(value, str):
            try:
                normalized_dataset[field_name] = int(value.strip())
            except ValueError:
                pass

    for field_name in ("quantization_split", "validation_split"):
        value = normalized_dataset.get(field_name)
        if isinstance(value, str):
            try:
                normalized_dataset[field_name] = float(value.strip())
            except ValueError:
                pass
    return normalized_config


def apply_time_series_regression_dataset_schema(
    config: dict[str, Any],
    operation_mode: str,
    dataset_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(config, dict):
        return config

    source_config = (
        dataset_context
        if isinstance(dataset_context, dict)
        else config
    )
    source_dataset = source_config.get("dataset")
    dataset_config = config.get("dataset")
    if not isinstance(dataset_config, dict):
        dataset_config = {}
        config["dataset"] = dataset_config

    dataset_name = get_config_string_value(
        source_config,
        ("dataset", "dataset_name"),
    ) or get_config_string_value(
        config,
        ("dataset", "dataset_name"),
    )
    if dataset_name.lower() not in {
        "electric_motor_temperature",
        "electric_motor_temperature_multi",
    }:
        config["dataset"] = (
            {"dataset_name": dataset_name} if dataset_name else {}
        )
        return config

    normalized_mode = operation_mode.strip().lower()
    mode_steps = CHAIN_STEP_DEFINITIONS.get(normalized_mode, [])
    is_training = normalized_mode == "training" or "training" in mode_steps
    is_evaluation = normalized_mode == "evaluation" or any(
        step.startswith("evaluation_") for step in mode_steps
    )
    is_prediction = normalized_mode == "prediction"
    is_quantization = (
        normalized_mode == "quantization"
        or "quantization" in mode_steps
    )
    preprocessing = source_config.get("preprocessing")
    standardization = (
        preprocessing.get("standardization")
        if isinstance(preprocessing, dict)
        else None
    )
    if isinstance(standardization, str):
        standardization = standardization.strip().lower() == "true"

    required_paths: list[str] = []
    if is_training:
        required_paths.extend(("training_path", "validation_path"))
    elif standardization is True:
        required_paths.append("training_path")
    if is_evaluation:
        required_paths.append("test_path")
    if is_prediction:
        required_paths.append("prediction_path")
    if is_quantization:
        required_paths.append("quantization_path")

    dataset_variant = (
        "multi" if dataset_name.lower().endswith("_multi") else "single"
    )
    dataset_root = f"datasets/ElectricMotorTemperature/{dataset_variant}"
    path_filenames = {
        "training_path": "training_data.npz",
        "validation_path": "validation_data.npz",
        "test_path": "test_data.npz",
        "prediction_path": "prediction_data.npz",
        "quantization_path": "quantization_data.npz",
    }
    existing_dataset = (
        source_dataset if isinstance(source_dataset, dict) else dataset_config
    )
    normalized_dataset = {"dataset_name": dataset_name}
    for path_name in required_paths:
        path_value = str(existing_dataset.get(path_name) or "").strip()
        if not path_value:
            path_value = f"{dataset_root}/{path_filenames[path_name]}"
        else:
            path_value = re.sub(
                r"datasets/ElectricMotorTemperature/(single|multi)/",
                f"{dataset_root}/",
                path_value,
                flags=re.IGNORECASE,
            )
        normalized_dataset[path_name] = path_value

    config["dataset"] = normalized_dataset
    return config


def build_checkpoint_form_config(
    checkpoint_presets: list[dict[str, Any]],
) -> dict[str, Any]:
    checkpoint_config: dict[str, Any] = {}
    for preset in checkpoint_presets:
        preset_config = preset.get("checkpoint_config")
        if isinstance(preset_config, dict):
            checkpoint_config = merge_missing_checkpoint_fields(
                checkpoint_config,
                preset_config,
            )
    return checkpoint_config


def get_checkpoint_form_config_for_context(
    use_case: str,
    framework: str,
    operation_mode: str,
    current_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checkpoint_presets = get_catalog_presets_for_context(
        use_case,
        framework,
        operation_mode,
    )
    checkpoint_presets = filter_checkpoint_presets_for_config(
        checkpoint_presets,
        current_config,
    )
    return build_checkpoint_form_config(
        checkpoint_presets
    )


def filter_checkpoint_presets_for_config(
    checkpoint_presets: list[dict[str, Any]],
    current_config: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if not isinstance(current_config, dict):
        return checkpoint_presets

    filtered_presets = checkpoint_presets
    selectors = (
        ("model_name", ("model", "model_name")),
        ("model_precision", ("model", "model_precision")),
        ("model_type", ("model", "model_type")),
        ("dataset_name", ("dataset", "dataset_name")),
        (
            "pretrained_dataset_name",
            ("model", "pretrained_dataset_name"),
        ),
    )
    for preset_key, config_path in selectors:
        selected_value = get_config_string_value(
            current_config,
            config_path,
        )
        if not selected_value:
            continue
        matching_presets = [
            preset
            for preset in filtered_presets
            if str(preset.get(preset_key, "")).strip().lower()
            == selected_value.lower()
        ]
        if matching_presets:
            filtered_presets = matching_presets
        elif preset_key in {
            "dataset_name",
            "model_name",
            "model_precision",
        }:
            return []

    nested_selectors = (
        ("dataset", "dataset_subsetname"),
        ("dataset", "format"),
    )
    for section_name, field_name in nested_selectors:
        selected_value = get_config_string_value(
            current_config,
            (section_name, field_name),
        )
        if not selected_value:
            continue
        matching_presets = []
        for preset in filtered_presets:
            checkpoint_config = preset.get("checkpoint_config")
            if not isinstance(checkpoint_config, dict):
                continue
            preset_value = get_config_string_value(
                checkpoint_config,
                (section_name, field_name),
            )
            if preset_value.lower() == selected_value.lower():
                matching_presets.append(preset)
        if matching_presets:
            filtered_presets = matching_presets
        elif field_name == "format":
            return []

    return filtered_presets


def is_checkpoint_select_field(path_parts: tuple[str, ...], value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    field_name = path_parts[-1].lower()
    if field_name.endswith(("_name", "_dir")):
        return False
    return not any(
        token in field_name
        for token in ("path", "file", "folder", "directory", "url")
    )


def build_checkpoint_field_options(
    checkpoint_presets: list[dict[str, Any]],
) -> dict[str, list[dict[str, str]]]:
    values_by_path: dict[str, list[str]] = {}

    def collect_values(value: Any, path_parts: tuple[str, ...]) -> None:
        if isinstance(value, dict):
            for key, nested_value in value.items():
                collect_values(nested_value, path_parts + (str(key),))
            return
        if not path_parts or not is_checkpoint_select_field(
            path_parts,
            value,
        ):
            return

        field_path = ".".join(path_parts)
        option_value = str(value)
        path_values = values_by_path.setdefault(field_path, [])
        if option_value not in path_values:
            path_values.append(option_value)

    for preset in checkpoint_presets:
        preset_config = preset.get("checkpoint_config")
        if isinstance(preset_config, dict):
            collect_values(preset_config, ())

    field_options = {
        field_path: [
            {"label": value, "value": value}
            for value in values
        ]
        for field_path, values in values_by_path.items()
    }
    return field_options


def get_current_checkpoint_field_options(
    use_case: str,
    framework: str,
    operation_mode: str,
    current_config: dict[str, Any],
) -> dict[str, list[dict[str, str]]]:
    checkpoint_presets = filter_checkpoint_presets_for_config(
        get_catalog_presets_for_context(
            use_case,
            framework,
            operation_mode,
        ),
        current_config,
    )
    field_options = deep_copy_data(
        build_checkpoint_field_options(checkpoint_presets)
    )
    for field_path, options in field_options.items():
        path_parts = tuple(field_path.split("."))
        current_value = get_config_value(current_config, path_parts)
        if not is_checkpoint_select_field(path_parts, current_value):
            continue
        current_text = str(current_value)
        if not any(
            option.get("value") == current_text
            for option in options
        ):
            options.insert(
                0,
                {"label": current_text, "value": current_text},
            )
    return field_options


def apply_checkpoint_form_values(
    config: dict[str, Any],
    form_values: dict[str, Any],
    use_case: str,
    framework: str,
    operation_mode: str,
) -> dict[str, Any]:
    checkpoint_config = get_checkpoint_form_config_for_context(
        use_case,
        framework,
        operation_mode,
        config,
    )
    next_config = deep_copy_data(config)

    for field_path, raw_value in form_values.items():
        field_path_text = str(field_path)
        if (
            not field_path_text
            or field_path_text.startswith("data_augmentation.")
        ):
            continue
        path_parts = tuple(field_path_text.split("."))
        reference_value = get_config_value(next_config, path_parts)
        if reference_value is None:
            reference_value = get_config_value(
                checkpoint_config,
                path_parts,
            )
        if reference_value is None and field_path_text == "model.model_precision":
            reference_value = ""
        if reference_value is None:
            continue
        try:
            parsed_value = parse_field_value(
                detect_kind(reference_value),
                raw_value,
                field_path_text,
            )
        except (TypeError, ValueError, yaml.YAMLError):
            continue
        assign_nested_value(next_config, field_path_text, parsed_value)

    return next_config


def get_dataset_filter_rule(
    use_case: str | None,
    framework: str | None,
) -> dict[str, Any] | None:
    use_case_rules = DATASET_FILTER_RULES.get(str(use_case or ""), {})
    rule = use_case_rules.get(normalize_catalog_framework(framework))
    return rule if isinstance(rule, dict) else None


def get_dataset_subset_rule(
    use_case: str | None,
    framework: str | None,
    dataset_name: str | None,
) -> tuple[tuple[str, ...], bool]:
    rule = get_dataset_filter_rule(use_case, framework)
    if not rule:
        return (), True

    normalized_dataset_name = str(dataset_name or "").strip().lower()
    subsets_by_dataset = rule.get("subsets", {})
    subset_names = (
        subsets_by_dataset.get(normalized_dataset_name, ())
        if isinstance(subsets_by_dataset, dict)
        else ()
    )
    optional_subsets = {
        str(value).strip().lower()
        for value in rule.get("optional_subsets", ())
    }
    return tuple(str(value) for value in subset_names), (
        normalized_dataset_name in optional_subsets
    )


def get_dataset_formats_for_context(
    use_case: str | None,
    framework: str | None,
    dataset_name: str | None,
) -> tuple[str, ...]:
    rule = get_dataset_filter_rule(use_case, framework)
    formats_by_dataset = rule.get("formats", {}) if rule else {}
    if not isinstance(formats_by_dataset, dict):
        return ()
    formats = formats_by_dataset.get(
        str(dataset_name or "").strip().lower(),
        (),
    )
    return tuple(str(value) for value in formats)


def normalize_object_detection_dataset_subset(
    config: dict[str, Any],
    use_case: str | None,
    framework: str | None,
) -> dict[str, Any]:
    if use_case != "object_detection":
        return config

    dataset_config = config.get("dataset")
    if not isinstance(dataset_config, dict):
        return config

    dataset_name = get_config_string_value(
        config,
        ("dataset", "dataset_name"),
    )
    allowed_subsets, subset_is_optional = get_dataset_subset_rule(
        use_case,
        framework,
        dataset_name,
    )
    current_subset = get_config_string_value(
        config,
        ("dataset", "dataset_subsetname"),
    )
    if current_subset in allowed_subsets or (
        not current_subset and subset_is_optional
    ):
        return config

    dataset_config["dataset_subsetname"] = (
        allowed_subsets[0]
        if allowed_subsets and not subset_is_optional
        else ""
    )
    return config


def validate_dataset_filter_selection(
    config: dict[str, Any],
    use_case: str | None,
    framework: str | None,
) -> list[str]:
    dataset_name = get_config_string_value(
        config,
        ("dataset", "dataset_name"),
    )
    if dataset_name.strip().lower() == "custom":
        return [
            "dataset.dataset_name: 'custom' is not supported. Select a "
            "catalog dataset."
        ]

    rule = get_dataset_filter_rule(use_case, framework)
    if not rule:
        return []

    errors: list[str] = []
    allowed_dataset_names = {
        str(value) for value in rule.get("dataset_names", ())
    }
    if dataset_name and dataset_name not in allowed_dataset_names:
        errors.append(
            f"dataset.dataset_name: '{dataset_name}' is not supported."
        )

    dataset_format = get_config_string_value(
        config,
        ("dataset", "format"),
    )
    allowed_dataset_formats = get_dataset_formats_for_context(
        use_case,
        framework,
        dataset_name,
    )
    if (
        dataset_format
        and allowed_dataset_formats
        and dataset_format not in allowed_dataset_formats
    ):
        errors.append(
            "dataset.format: "
            f"'{dataset_format}' is not supported for '{dataset_name}'."
        )

    allowed_subset_names, subset_is_optional = get_dataset_subset_rule(
        use_case,
        framework,
        dataset_name,
    )
    dataset_subset_name = get_config_string_value(
        config,
        ("dataset", "dataset_subsetname"),
    )
    if dataset_subset_name and dataset_subset_name not in allowed_subset_names:
        errors.append(
            "dataset.dataset_subsetname: "
            f"'{dataset_subset_name}' is not supported for '{dataset_name}'."
        )
    elif (
        allowed_subset_names
        and not dataset_subset_name
        and not subset_is_optional
    ):
        errors.append(
            "dataset.dataset_subsetname: this field is required for "
            f"'{dataset_name}'."
        )

    allowed_pretrained_names = rule.get("pretrained_dataset_names")
    pretrained_dataset_name = get_config_string_value(
        config,
        ("model", "pretrained_dataset_name"),
    )
    if allowed_pretrained_names is not None and pretrained_dataset_name:
        if pretrained_dataset_name not in {
            str(value) for value in allowed_pretrained_names
        }:
            errors.append(
                "model.pretrained_dataset_name: "
                f"'{pretrained_dataset_name}' is not supported."
            )
    return errors


def build_embedded_ui_catalog_options(
    use_case: str,
    framework: str,
    operation_mode: str,
    config: dict[str, Any],
) -> dict[str, list[dict[str, str]]]:
    catalog = require_catalog_db().get_ui_catalog(use_case)
    if not isinstance(catalog, dict):
        return {}
    filters = catalog.get("filters")
    models = catalog.get("models")
    if not isinstance(filters, dict) or not isinstance(models, dict):
        return {}

    by_framework = filters.get("by_framework")
    framework_filters = (
        by_framework.get(framework)
        if isinstance(by_framework, dict)
        else None
    )
    if not isinstance(framework_filters, dict):
        framework_filters = {}

    def unique_text_values(values: Any) -> list[str]:
        if not isinstance(values, list):
            return []
        unique_values: list[str] = []
        for value in values:
            if value in (None, ""):
                continue
            text = str(value)
            if text not in unique_values:
                unique_values.append(text)
        return unique_values

    def to_options(values: list[str]) -> list[dict[str, str]]:
        return [{"label": value, "value": value} for value in values]

    def checkpoint_supports_operation_mode(
        precision: str,
        checkpoint: dict[str, Any],
    ) -> bool:
        checkpoint_mode = str(
            checkpoint.get("default_operation_mode") or ""
        ).strip().lower()
        if checkpoint_mode == "benchmark":
            checkpoint_mode = "benchmarking"
        selected_mode = operation_mode.strip().lower()
        if checkpoint_mode == selected_mode:
            return True
        is_float_checkpoint = precision == "float32"
        is_semantic_segmentation_tf_inference = (
            use_case == "semantic_segmentation"
            and normalize_catalog_framework(framework) == "tensorflow"
            and selected_mode in {"evaluation", "prediction"}
        )
        if is_semantic_segmentation_tf_inference:
            return is_float_checkpoint or checkpoint_mode == "benchmarking" or (
                checkpoint_mode.startswith("chain_")
                and checkpoint_mode.endswith("b")
            )
        if selected_mode == "training":
            return is_float_checkpoint and checkpoint_mode in {
                "training",
                "chain_tqe",
                "chain_tqeb",
            }
        if selected_mode == "evaluation":
            return is_float_checkpoint and checkpoint_mode in {
                "training",
                "evaluation",
                "chain_tqe",
                "chain_tqeb",
                "chain_eqe",
                "chain_eqeb",
            }
        if selected_mode == "quantization":
            return is_float_checkpoint and checkpoint_mode in {
                "quantization",
                "chain_tqe",
                "chain_tqeb",
                "chain_eqe",
                "chain_eqeb",
                "chain_qb",
                "chain_qd",
            }
        if selected_mode == "prediction":
            return is_float_checkpoint
        if selected_mode == "benchmarking":
            return checkpoint_mode == "benchmarking" or (
                checkpoint_mode.startswith("chain_")
                and checkpoint_mode.endswith("b")
            )
        if selected_mode == "deployment":
            return checkpoint_mode == "deployment" or (
                checkpoint_mode.startswith("chain_")
                and checkpoint_mode.endswith("d")
            )
        if selected_mode.startswith("chain_"):
            return is_float_checkpoint and checkpoint_mode in {
                "training",
                "evaluation",
                "quantization",
            } or (
                is_float_checkpoint
                and checkpoint_mode.startswith("chain_")
            )
        return False

    def matching_checkpoints(
        variant: dict[str, Any],
    ) -> list[tuple[str, dict[str, Any]]]:
        checkpoints = variant.get("checkpoints")
        if not isinstance(checkpoints, dict):
            return []
        return [
            (str(precision), checkpoint)
            for precision, checkpoint in checkpoints.items()
            if isinstance(checkpoint, dict)
            and checkpoint_supports_operation_mode(
                str(precision),
                checkpoint,
            )
        ]

    def get_model_variants(model_name: str) -> list[dict[str, Any]]:
        model_entry = models.get(model_name)
        raw_variants = (
            model_entry.get("variants")
            if isinstance(model_entry, dict)
            else []
        )
        if not isinstance(raw_variants, list):
            return []
        return [
            variant
            for variant in raw_variants
            if isinstance(variant, dict)
            and normalize_catalog_framework(variant.get("framework"))
            == framework
            and matching_checkpoints(variant)
        ]

    model_names = [
        model_name
        for model_name in unique_text_values(
            framework_filters.get("models")
        )
        if get_model_variants(model_name)
    ]
    tsai_training_mode = (
        use_case in TSAI_USE_CASES
        and operation_mode.strip().lower() in TRAINING_OPERATION_MODES
    )
    if tsai_training_mode:
        model_names = discover_tsai_trainable_model_names(use_case)
    current_model_name = get_config_string_value(
        config,
        ("model", "model_name"),
    )
    variants = get_model_variants(current_model_name)

    dataset_names = unique_text_values(
        [variant.get("dataset_name") for variant in variants]
    ) or unique_text_values(framework_filters.get("dataset_name"))
    if (
        use_case in TSAI_USE_CASES
        and get_config_string_value(config, ("model", "model_path"))
    ):
        variants = []
        dataset_names = unique_text_values(
            framework_filters.get("dataset_name")
        )
    pretrained_dataset_names = unique_text_values(
        [
            variant.get("pretrained_dataset_name")
            for variant in variants
        ]
    ) or unique_text_values(
        framework_filters.get("pretrained_dataset_name")
    )
    dataset_rule = get_dataset_filter_rule(use_case, framework)
    if dataset_rule:
        dataset_names = unique_text_values(dataset_rule.get("dataset_names"))
        if "pretrained_dataset_names" in dataset_rule:
            pretrained_dataset_names = unique_text_values(
                dataset_rule.get("pretrained_dataset_names")
            )

    current_dataset_name = get_config_string_value(
        config,
        ("dataset", "dataset_name"),
    )
    compatible_variants = variants
    if current_dataset_name:
        dataset_variants = [
            variant
            for variant in compatible_variants
            if str(variant.get("dataset_name") or "").lower()
            == current_dataset_name.lower()
        ]
        if dataset_variants:
            compatible_variants = dataset_variants

    dataset_subset_names = unique_text_values(
        [
            variant.get("dataset_subsetname")
            for variant in compatible_variants
        ]
    )
    if (
        should_inject_pretrained_dataset_field(use_case, operation_mode)
        and not pretrained_dataset_names
    ):
        if use_case == "human_activity_recognition":
            pretrained_dataset_names = dataset_names
        elif use_case == "hand_posture":
            pretrained_dataset_names = unique_text_values(
                [
                    "_".join(
                        value
                        for value in (
                            str(variant.get("dataset_name") or "").strip(),
                            str(
                                variant.get("dataset_subsetname") or ""
                            ).strip(),
                        )
                        if value
                    )
                    for variant in variants
                ]
            )
    subset_is_optional = False
    if dataset_rule:
        configured_subsets, subset_is_optional = get_dataset_subset_rule(
            use_case,
            framework,
            current_dataset_name,
        )
        dataset_subset_names = list(configured_subsets)
    current_dataset_subset_name = get_config_string_value(
        config,
        ("dataset", "dataset_subsetname"),
    )
    if current_dataset_subset_name:
        subset_variants = [
            variant
            for variant in compatible_variants
            if str(variant.get("dataset_subsetname") or "").lower()
            == current_dataset_subset_name.lower()
        ]
        if subset_variants:
            compatible_variants = subset_variants

    model_types = unique_text_values(
        [variant.get("model_type") for variant in compatible_variants]
    ) or unique_text_values(filters.get("model_types"))
    current_model_type = get_config_string_value(
        config,
        ("model", "model_type"),
    )
    if current_model_type:
        model_type_variants = [
            variant
            for variant in compatible_variants
            if str(variant.get("model_type") or "").lower()
            == current_model_type.lower()
        ]
        if model_type_variants:
            compatible_variants = model_type_variants

    input_shapes: list[str] = []
    for variant in compatible_variants:
        shape_value = format_shape_option_value(
            normalize_shape_signature(variant.get("input_shape"))
        )
        if shape_value and shape_value not in input_shapes:
            input_shapes.append(shape_value)

    restrict_training_shape_to_template = not (
        use_case in {"object_detection", "semantic_segmentation"}
        and normalize_catalog_framework(framework) == "tensorflow"
    )
    if (
        operation_mode.strip().lower() == "training"
        and restrict_training_shape_to_template
    ):
        training_shape = get_config_input_shape_option_value(config)
        if training_shape:
            input_shapes = [training_shape]
            compatible_variants = [
                variant
                for variant in compatible_variants
                if normalize_shape_signature(variant.get("input_shape"))
                == normalize_shape_signature(training_shape)
            ]

    current_shape = get_config_input_shape_option_value(config)
    precision_variants = compatible_variants
    if current_shape:
        shape_signature = normalize_shape_signature(current_shape)
        shape_variants = [
            variant
            for variant in precision_variants
            if normalize_shape_signature(variant.get("input_shape"))
            == shape_signature
        ]
        if shape_variants:
            precision_variants = shape_variants

    precisions: list[str] = []
    checkpoint_details: list[dict[str, Any]] = []
    for variant in precision_variants:
        for precision, checkpoint in matching_checkpoints(variant):
            if precision not in precisions:
                precisions.append(precision)
            checkpoint_details.append(
                {
                    **checkpoint,
                    "precision": precision,
                }
            )

    current_precision = get_config_string_value(
        config,
        ("model", "model_precision"),
    )
    if current_precision:
        matching_details = [
            checkpoint
            for checkpoint in checkpoint_details
            if checkpoint.get("precision") == current_precision
        ]
        if matching_details:
            checkpoint_details = matching_details

    if tsai_training_mode:
        precisions = []

    options: dict[str, list[dict[str, str]]] = {}
    if model_names:
        options["model.model_name"] = to_options(model_names)
    if dataset_names:
        options["dataset.dataset_name"] = to_options(dataset_names)
    if dataset_subset_names:
        subset_options = to_options(dataset_subset_names)
        if subset_is_optional:
            subset_options.insert(
                0,
                {"label": "None", "value": EMPTY_DATASET_SUBSET_OPTION},
            )
        options["dataset.dataset_subsetname"] = subset_options
    elif dataset_rule and subset_is_optional:
        options["dataset.dataset_subsetname"] = [
            {"label": "None", "value": EMPTY_DATASET_SUBSET_OPTION}
        ]
    if pretrained_dataset_names:
        options["model.pretrained_dataset_name"] = to_options(
            pretrained_dataset_names
        )
    if input_shapes:
        options["model.input_shape"] = to_options(input_shapes)
    if model_types:
        options["model.model_type"] = to_options(model_types)
    if precisions:
        options["model.model_precision"] = to_options(precisions)

    detail_fields = {
        "quantization.quantizer": "quantizer",
        "quantization.operating_mode": "quantization_operating_mode",
        "benchmarking.board": "board",
    }
    for field_path, detail_key in detail_fields.items():
        values = unique_text_values(
            [checkpoint.get(detail_key) for checkpoint in checkpoint_details]
        )
        filter_values = unique_text_values(
            {
                "quantization.quantizer": filters.get("quantizers"),
                "quantization.operating_mode": filters.get(
                    "quantization_operating_modes"
                ),
                "benchmarking.board": filters.get("boards"),
            }.get(field_path)
        )
        if field_path == "benchmarking.board":
            values = unique_text_values([*values, *filter_values])
        elif not values:
            values = filter_values
        if values:
            options[field_path] = to_options(values)

    return options


def get_model_presets_for_framework(
    use_case: str | None,
    framework: str | None,
) -> list[dict[str, Any]]:
    if not use_case or not framework:
        return []

    matching_presets = [
        preset
        for preset in load_model_presets_for_use_case(use_case)
        if preset.get("framework") == framework
    ]
    return sorted(
        matching_presets,
        key=lambda preset: str(preset.get("label", "")),
    )


def format_model_family_label(family_name: str) -> str:
    return family_name.replace("_", " ").title()


def summarize_labels(
    labels: list[str],
    max_items: int = 5,
) -> str:
    cleaned_labels = [label for label in labels if label]
    if not cleaned_labels:
        return ""

    visible_labels = cleaned_labels[:max_items]
    summary = ", ".join(visible_labels)
    remaining_count = len(cleaned_labels) - len(visible_labels)
    if remaining_count > 0:
        summary = f"{summary}, +{remaining_count} more"
    return summary


def filter_model_presets_by_model_name(
    model_presets: list[dict[str, Any]],
    selected_model_name: str | None,
) -> list[dict[str, Any]]:
    if not selected_model_name:
        return model_presets

    return [
        preset
        for preset in model_presets
        if str(preset.get("model_name", "")).strip() == selected_model_name
    ]


def filter_model_presets_by_model_type(
    model_presets: list[dict[str, Any]],
    selected_model_type: str | None,
) -> list[dict[str, Any]]:
    if not selected_model_type:
        return model_presets

    normalized_model_type = selected_model_type.strip().lower()
    if not normalized_model_type:
        return model_presets

    return [
        preset
        for preset in model_presets
        if str(preset.get("model_type", "")).strip().lower()
        == normalized_model_type
    ]


def filter_model_presets_by_dataset_name(
    model_presets: list[dict[str, Any]],
    selected_dataset_name: str | None,
) -> list[dict[str, Any]]:
    if not selected_dataset_name:
        return model_presets

    normalized_dataset_name = selected_dataset_name.strip().lower()
    if not normalized_dataset_name:
        return model_presets

    return [
        preset
        for preset in model_presets
        if str(preset.get("dataset_name", "")).strip().lower()
        == normalized_dataset_name
    ]


def build_model_precision_options(
    model_presets: list[dict[str, Any]],
) -> list[dict[str, str]]:
    precisions = {
        str(preset.get("model_precision", "")).strip()
        for preset in model_presets
        if str(preset.get("model_precision", "")).strip()
    }
    return [
        {"label": precision, "value": precision}
        for precision in sorted(
            precisions,
            key=lambda value: (value != "float32", value),
        )
    ]


def is_custom_dataset_name(selected_dataset_name: str | None) -> bool:
    if not selected_dataset_name:
        return False
    return selected_dataset_name.strip().lower() == "custom"


def format_shape_option_value(shape_signature: tuple[str, ...]) -> str:
    if not shape_signature:
        return ""
    return f"[{', '.join(shape_signature)}]"


def normalize_input_shape_value(value: Any) -> Any:
    parsed_sequence = parse_sequence_literal(value)
    if parsed_sequence is None:
        if isinstance(value, str):
            return value.strip()
        return value
    return tuple(parsed_sequence)


def resolve_input_shape_option_value(
    selected_input_shape: Any,
    input_shape_options: list[dict[str, str]] | None,
) -> str:
    normalized_input_shape = format_shape_option_value(
        normalize_shape_signature(selected_input_shape)
    )
    if input_shape_options and has_select_option(
        input_shape_options,
        normalized_input_shape,
    ):
        return normalized_input_shape
    if not input_shape_options:
        return normalized_input_shape
    return str(input_shape_options[0].get("value", ""))


def assign_input_shape_value(
    config: dict[str, Any],
    selected_input_shape: str,
) -> None:
    config.setdefault("model", {})
    if not isinstance(config.get("model"), dict):
        config["model"] = {}
    config["model"]["input_shape"] = normalize_input_shape_value(
        selected_input_shape
    )


def normalize_config_input_shape_selection(
    config: dict[str, Any],
    use_case: str | None,
    framework: str | None,
) -> dict[str, Any]:
    if not isinstance(config, dict):
        return config

    if (
        use_case in OPTIONAL_INPUT_SHAPE_WITH_MODEL_PATH_USE_CASES
        and bool(get_config_string_value(config, ("model", "model_path")))
    ):
        return normalize_custom_model_input_shape(config, use_case)

    if (
        use_case in {"object_detection", "semantic_segmentation"}
        and normalize_catalog_framework(framework) == "tensorflow"
    ):
        return config

    if (
        (
            use_case in {*TSAI_USE_CASES, "human_activity_recognition"}
            and get_config_string_value(config, ("operation_mode",))
            in TRAINING_OPERATION_MODES
        )
        or (
            use_case in TSAI_USE_CASES
            and bool(
                get_config_string_value(config, ("model", "model_path"))
            )
        )
    ):
        return config

    current_model_name = get_config_string_value(
        config,
        ("model", "model_name"),
    )
    current_dataset_name = get_config_string_value(
        config,
        ("dataset", "dataset_name"),
    )
    model_presets = filter_model_presets_by_model_name(
        get_model_presets_for_framework(use_case, framework),
        current_model_name,
    )
    input_shape_options = build_input_shape_options(
        filter_model_presets_by_dataset_name(
            model_presets,
            current_dataset_name,
        ),
        framework,
    )
    if not input_shape_options:
        return config

    current_input_shape = get_config_input_shape_option_value(config)
    resolved_input_shape = resolve_input_shape_option_value(
        current_input_shape,
        input_shape_options,
    )
    if resolved_input_shape == current_input_shape:
        return config

    assign_input_shape_value(config, resolved_input_shape)
    return config


def normalize_pose_training_model_selection(
    config: dict[str, Any],
    use_case: str | None,
    operation_mode: str | None,
) -> dict[str, Any]:
    if (
        not isinstance(config, dict)
        or use_case != "pose_estimation"
        or not is_pose_training_operation_mode(operation_mode)
    ):
        return config

    model_config = config.setdefault("model", {})
    if not isinstance(model_config, dict):
        model_config = {}
        config["model"] = model_config
    model_config["model_type"] = POSE_ESTIMATION_TRAINING_MODEL_TYPE
    model_config["model_name"] = POSE_ESTIMATION_TRAINING_MODEL_NAME
    model_config.pop("model_path", None)
    return config


def normalize_custom_model_input_shape(
    config: dict[str, Any],
    use_case: str | None,
) -> dict[str, Any]:
    if (
        not isinstance(config, dict)
        or use_case not in OPTIONAL_INPUT_SHAPE_WITH_MODEL_PATH_USE_CASES
    ):
        return config

    model_config = config.get("model")
    if not isinstance(model_config, dict) or not str(
        model_config.get("model_path") or ""
    ).strip():
        return config

    model_config.pop("model_name", None)
    model_config.pop("input_shape", None)
    return config


def filter_model_presets_by_input_shape(
    model_presets: list[dict[str, Any]],
    selected_input_shape: Any,
) -> list[dict[str, Any]]:
    selected_shape_signature = normalize_shape_signature(selected_input_shape)
    if not selected_shape_signature:
        return model_presets

    return [
        preset
        for preset in model_presets
        if normalize_shape_signature(preset.get("input_shape"))
        == selected_shape_signature
    ]


def fill_missing_nested_values(target: Any, defaults: Any) -> Any:
    if isinstance(target, dict) and isinstance(defaults, dict):
        filled = {key: deep_copy_data(value) for key, value in target.items()}
        for key, default_value in defaults.items():
            if key not in filled:
                filled[key] = deep_copy_data(default_value)
                continue
            filled[key] = fill_missing_nested_values(
                filled[key],
                default_value,
            )
        return filled

    if target in (None, "", [], {}):
        return deep_copy_data(defaults)

    return target


def coerce_nested_values_like_template(
    value: Any,
    template_value: Any,
    path: tuple[str, ...] = (),
) -> Any:
    if isinstance(value, dict) and isinstance(template_value, dict):
        return {
            key: coerce_nested_values_like_template(
                nested_value,
                template_value.get(key),
                path + (key,),
            )
            for key, nested_value in value.items()
        }
    if not isinstance(value, str) or isinstance(template_value, str):
        return value
    if template_value is None:
        return value

    try:
        return parse_field_value(
            detect_kind(template_value),
            value,
            ".".join(path),
        )
    except (TypeError, ValueError, yaml.YAMLError):
        return value


def blank_template_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: blank_template_value(nested_value)
            for key, nested_value in value.items()
        }
    if isinstance(value, list):
        return []
    if isinstance(value, tuple):
        return ""
    return None


def build_custom_dataset_section(
    use_case: str | None,
    framework: str | None,
    operation_mode: str | None,
) -> dict[str, Any]:
    if not use_case or not framework or not operation_mode:
        return {"dataset_name": "custom"}

    template_config, _ = prepare_template(
        use_case,
        framework,
        operation_mode,
    )
    template_dataset = template_config.get("dataset")
    if not isinstance(template_dataset, dict):
        return {"dataset_name": "custom"}

    cleared_dataset = blank_template_value(template_dataset)
    if not isinstance(cleared_dataset, dict):
        cleared_dataset = {}
    cleared_dataset["dataset_name"] = "custom"
    return cleared_dataset


def collect_leaf_field_paths(
    value: Any,
    prefix: tuple[str, ...],
) -> list[str]:
    if isinstance(value, dict):
        field_paths: list[str] = []
        for key, nested_value in value.items():
            field_paths.extend(
                collect_leaf_field_paths(
                    nested_value,
                    prefix + (str(key),),
                )
            )
        return field_paths

    if not prefix:
        return []
    return [".".join(prefix)]


def collect_scalar_leaf_field_paths(
    value: Any,
    prefix: tuple[str, ...],
) -> list[tuple[str, ...]]:
    if isinstance(value, dict):
        field_paths: list[tuple[str, ...]] = []
        for key, nested_value in value.items():
            field_paths.extend(
                collect_scalar_leaf_field_paths(
                    nested_value,
                    prefix + (str(key),),
                )
            )
        return field_paths

    if not prefix or value in (None, ""):
        return []

    if isinstance(value, dict):
        return []

    return [prefix]


def build_template_bound_subtree_select_options(
    template_config: dict[str, Any] | None,
    subtree_path: tuple[str, ...],
    current_config: dict[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    subtree_value = get_config_value(template_config, subtree_path)
    if not isinstance(subtree_value, dict):
        return {}

    dynamic_options: dict[str, list[dict[str, Any]]] = {}
    for path_parts in collect_scalar_leaf_field_paths(
        subtree_value,
        subtree_path,
    ):
        option_list = build_template_bound_select_options(
            template_config,
            path_parts,
            get_config_value(current_config, path_parts),
        )
        if option_list:
            dynamic_options[".".join(path_parts)] = option_list

    return dynamic_options


def build_template_bound_subtree_select_options_for_context(
    use_case: str | None,
    framework: str | None,
    template_config: dict[str, Any] | None,
    subtree_path: tuple[str, ...],
    current_config: dict[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    dynamic_options = build_template_bound_subtree_select_options(
        template_config,
        subtree_path,
        current_config,
    )
    quantizer = get_config_string_value(
        current_config,
        ("quantization", "quantizer"),
    ) or get_config_string_value(
        template_config,
        ("quantization", "quantizer"),
    )
    is_dynamic_quantization = (
        use_case in QUANTIZATION_QUANTIZERS_BY_USE_CASE
        and subtree_path == ("quantization",)
    )
    if is_dynamic_quantization:
        dynamic_options["quantization.quantizer"] = [
            {"label": value, "value": value}
            for value in QUANTIZATION_QUANTIZERS_BY_USE_CASE[use_case]
        ]
        dynamic_options["quantization.quantization_type"] = [
            {"label": "PTQ", "value": "PTQ"},
        ]
        dynamic_options["quantization.granularity"] = [
            {"label": value, "value": value}
            for value in ("per_channel", "per_tensor")
        ]
        if quantizer.lower() != "onnx_quantizer":
            io_type_options = [
                {"label": value, "value": value}
                for value in ("int8", "uint8", "float")
            ]
            dynamic_options["quantization.quantization_input_type"] = (
                io_type_options
            )
            dynamic_options["quantization.quantization_output_type"] = (
                io_type_options
            )
    supports_onnx_operating_modes = bool(
        ONNX_QUANTIZATION_OPERATING_MODES_BY_USE_CASE.get(use_case)
    )
    if (
        is_dynamic_quantization
        and quantizer.lower() == "onnx_quantizer"
        and supports_onnx_operating_modes
    ):
        dynamic_options["quantization.operating_mode"] = [
            {"label": mode, "value": mode}
            for mode in ONNX_QUANTIZATION_OPERATING_MODES_BY_USE_CASE[
                use_case
            ]
        ]
        dynamic_options["quantization.target_opset"] = [
            {"label": "21", "value": 21}
        ]
        quant_type_options = [
            {"label": value.lower(), "value": value}
            for value in ("Int4", "Int8", "Int16")
        ]
        dynamic_options[
            "quantization.onnx_quant_parameters.weightType"
        ] = quant_type_options
        dynamic_options[
            "quantization.onnx_quant_parameters.activType"
        ] = quant_type_options
        dynamic_options[
            "quantization.onnx_quant_parameters.calibrate_method"
        ] = [
            {"label": value, "value": value}
            for value in ("MinMax", "Entropy", "Percentile")
        ]

    return dynamic_options


@lru_cache(maxsize=None)
def get_operation_mode_template_top_level_keys(
    use_case: str | None,
    framework: str | None,
    operation_mode: str | None,
) -> tuple[str, ...]:
    if not use_case or not framework or not operation_mode:
        return ()

    template_data = require_catalog_db().get_template_yaml(
        use_case,
        framework,
        operation_mode,
    )
    allowed_keys: dict[str, None] = {}
    if isinstance(template_data, dict):
        allowed_keys.update((str(key), None) for key in template_data)

    for preset in get_catalog_presets_for_context(
        use_case,
        framework,
        operation_mode,
    ):
        checkpoint_config = preset.get("checkpoint_config")
        if isinstance(checkpoint_config, dict):
            allowed_keys.update(
                (str(key), None) for key in checkpoint_config
            )

    return tuple(allowed_keys)


def filter_preset_patch_to_allowed_sections(
    preset_patch: dict[str, Any],
    allowed_top_level_keys: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    if not allowed_top_level_keys:
        return preset_patch

    allowed_keys = set(allowed_top_level_keys)
    return {
        key: value
        for key, value in preset_patch.items()
        if key in allowed_keys
    }


def get_preset_updated_field_paths(
    preset: dict[str, Any] | None,
    preserve_model_input_shape: bool = False,
    allowed_top_level_keys: tuple[str, ...] | None = None,
) -> list[str]:
    if not preset:
        return []

    preset_patch = preset.get("patch")
    if not isinstance(preset_patch, dict):
        return []
    preset_patch = filter_preset_patch_to_allowed_sections(
        preset_patch,
        allowed_top_level_keys,
    )

    field_paths: list[str] = []

    model_patch = preset_patch.get("model")
    if isinstance(model_patch, dict):
        if (
            not preserve_model_input_shape
            and model_patch.get("input_shape") not in (None, "")
        ):
            field_paths.append("model.input_shape")
        if model_patch.get("model_precision") not in (None, ""):
            field_paths.append("model.model_precision")

    dataset_patch = preset_patch.get("dataset")
    if isinstance(dataset_patch, dict):
        field_paths.extend(
            collect_leaf_field_paths(dataset_patch, ("dataset",))
        )

    if "class_names" in preset_patch:
        field_paths.append("class_names")

    if "classes_file_path" in preset_patch:
        field_paths.append("classes_file_path")

    preprocessing_patch = preset_patch.get("preprocessing")
    if isinstance(preprocessing_patch, dict):
        field_paths.extend(
            collect_leaf_field_paths(
                preprocessing_patch,
                ("preprocessing",),
            )
        )

    quantization_patch = preset_patch.get("quantization")
    if isinstance(quantization_patch, dict):
        field_paths.extend(
            collect_leaf_field_paths(
                quantization_patch,
                ("quantization",),
            )
        )

    return sorted(set(field_paths))


def apply_section_preset_patch(
    current_value: Any,
    preset_value: Any,
    overwrite_existing: bool,
) -> Any:
    """Apply a preset section by replacement or missing-value completion."""

    if overwrite_existing:
        return deep_copy_data(preset_value)
    return fill_missing_nested_values(current_value, preset_value)


def filter_dataset_patch_to_existing_keys(
    current_dataset: Any,
    dataset_patch: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(current_dataset, dict):
        return deep_copy_data(dataset_patch)

    allowed_keys = set(current_dataset.keys())
    allowed_keys.update(DATASET_CLASS_METADATA_KEYS)
    return {
        key: deep_copy_data(value)
        for key, value in dataset_patch.items()
        if key in allowed_keys
    }


def filter_model_presets_by_dataset_format(
    model_presets: list[dict[str, Any]],
    selected_dataset_format: str | None,
) -> list[dict[str, Any]]:
    if not selected_dataset_format:
        return model_presets

    normalized_format = selected_dataset_format.strip().lower()
    matching_presets: list[dict[str, Any]] = []
    for preset in model_presets:
        preset_patch = preset.get("patch")
        preset_dataset = (
            preset_patch.get("dataset")
            if isinstance(preset_patch, dict)
            else None
        )
        preset_format = (
            str(preset_dataset.get("format", "")).strip().lower()
            if isinstance(preset_dataset, dict)
            else ""
        )
        if preset_format == normalized_format:
            matching_presets.append(preset)
    return matching_presets


def filter_model_presets_by_dataset_selection(
    model_presets: list[dict[str, Any]],
    use_case: str | None,
    framework: str | None,
    selected_dataset_name: str | None,
    selected_dataset_format: str | None,
) -> list[dict[str, Any]]:
    matching_presets = filter_model_presets_by_dataset_name(
        model_presets,
        selected_dataset_name,
    )
    if (
        use_case == "object_detection"
        and normalize_catalog_framework(framework) == "tensorflow"
        and str(selected_dataset_name or "").strip().lower() == "coco"
        and str(selected_dataset_format or "").strip().lower()
        == "darknet_yolo"
    ):
        legacy_darknet_presets = [
            preset
            for preset in model_presets
            if str(preset.get("dataset_name", "")).strip().lower()
            == "darknet_yolo"
        ]
        matching_presets = [
            *matching_presets,
            *legacy_darknet_presets,
        ]
    return filter_model_presets_by_dataset_format(
        matching_presets,
        selected_dataset_format,
    )


def get_preferred_model_preset(
    use_case: str | None,
    framework: str | None,
    operation_mode: str | None,
    selected_model_name: str | None,
    selected_dataset_name: str | None = None,
    selected_input_shape: Any = None,
) -> dict[str, Any] | None:
    if not selected_model_name:
        return None

    direct_presets = filter_model_presets_by_model_name(
        get_model_presets_for_context(use_case, framework, operation_mode),
        selected_model_name,
    )
    if is_custom_dataset_name(selected_dataset_name):
        direct_shape_presets = filter_model_presets_by_input_shape(
            direct_presets,
            selected_input_shape,
        )
        if direct_shape_presets:
            return direct_shape_presets[0]
        return None

    direct_dataset_presets = filter_model_presets_by_dataset_name(
        direct_presets,
        selected_dataset_name,
    )
    direct_shape_presets = filter_model_presets_by_input_shape(
        direct_dataset_presets,
        selected_input_shape,
    )
    if direct_shape_presets:
        return direct_shape_presets[0]
    if direct_dataset_presets:
        return direct_dataset_presets[0]
    direct_shape_presets = filter_model_presets_by_input_shape(
        direct_presets,
        selected_input_shape,
    )
    if direct_shape_presets:
        return direct_shape_presets[0]
    if direct_presets:
        return direct_presets[0]

    framework_presets = filter_model_presets_by_model_name(
        get_model_presets_for_framework(use_case, framework),
        selected_model_name,
    )
    if is_custom_dataset_name(selected_dataset_name):
        framework_shape_presets = filter_model_presets_by_input_shape(
            framework_presets,
            selected_input_shape,
        )
        if framework_shape_presets:
            return framework_shape_presets[0]
        return None

    framework_dataset_presets = filter_model_presets_by_dataset_name(
        framework_presets,
        selected_dataset_name,
    )
    framework_shape_presets = filter_model_presets_by_input_shape(
        framework_dataset_presets,
        selected_input_shape,
    )
    if framework_shape_presets:
        return framework_shape_presets[0]
    if framework_dataset_presets:
        return framework_dataset_presets[0]
    framework_shape_presets = filter_model_presets_by_input_shape(
        framework_presets,
        selected_input_shape,
    )
    if framework_shape_presets:
        return framework_shape_presets[0]
    if framework_presets:
        return framework_presets[0]

    return None


def get_exact_dataset_model_preset(
    use_case: str | None,
    framework: str | None,
    operation_mode: str | None,
    selected_model_name: str | None,
    selected_dataset_name: str | None,
    selected_input_shape: Any = None,
    selected_dataset_format: str | None = None,
) -> dict[str, Any] | None:
    if not selected_model_name or not selected_dataset_name:
        return None

    direct_presets = filter_model_presets_by_model_name(
        get_model_presets_for_context(use_case, framework, operation_mode),
        selected_model_name,
    )
    direct_dataset_presets = filter_model_presets_by_dataset_selection(
        direct_presets,
        use_case,
        framework,
        selected_dataset_name,
        selected_dataset_format,
    )
    direct_shape_presets = filter_model_presets_by_input_shape(
        direct_dataset_presets,
        selected_input_shape,
    )
    framework_presets = filter_model_presets_by_model_name(
        get_model_presets_for_framework(use_case, framework),
        selected_model_name,
    )
    framework_dataset_presets = filter_model_presets_by_dataset_selection(
        framework_presets,
        use_case,
        framework,
        selected_dataset_name,
        selected_dataset_format,
    )
    framework_shape_presets = filter_model_presets_by_input_shape(
        framework_dataset_presets,
        selected_input_shape,
    )
    direct_dataset_metadata_presets = filter_model_presets_by_dataset_selection(
        get_model_presets_for_context(use_case, framework, operation_mode),
        use_case,
        framework,
        selected_dataset_name,
        selected_dataset_format,
    )
    direct_dataset_metadata_shape_presets = (
        filter_model_presets_by_input_shape(
            direct_dataset_metadata_presets,
            selected_input_shape,
        )
    )
    framework_dataset_metadata_presets = (
        filter_model_presets_by_dataset_selection(
            get_model_presets_for_framework(use_case, framework),
            use_case,
            framework,
            selected_dataset_name,
            selected_dataset_format,
        )
    )
    framework_dataset_metadata_shape_presets = (
        filter_model_presets_by_input_shape(
            framework_dataset_metadata_presets,
            selected_input_shape,
        )
    )

    candidate_groups: tuple[list[dict[str, Any]], ...] = (
        direct_shape_presets,
        direct_dataset_presets,
        framework_shape_presets,
        framework_dataset_presets,
        direct_dataset_metadata_shape_presets,
        direct_dataset_metadata_presets,
        framework_dataset_metadata_shape_presets,
        framework_dataset_metadata_presets,
    )
    if selected_dataset_format:
        candidate_groups = tuple(
            filter_model_presets_by_dataset_format(
                group,
                selected_dataset_format,
            )
            for group in candidate_groups
        )
    primary_preset = next(
        (group[0] for group in candidate_groups if group),
        None,
    )
    if primary_preset is None:
        return None

    enriched_preset = deep_copy_data(primary_preset)
    enriched_patch = enriched_preset.get("patch")
    if not isinstance(enriched_patch, dict):
        enriched_patch = {}
        enriched_preset["patch"] = enriched_patch

    enriched_dataset = enriched_patch.get("dataset")
    if not isinstance(enriched_dataset, dict):
        enriched_dataset = {}
        enriched_patch["dataset"] = enriched_dataset

    primary_dataset_format = str(
        enriched_dataset.get("format") or selected_dataset_format or ""
    ).strip().lower()

    candidates = [
        preset
        for group in candidate_groups
        for preset in group
    ]
    if primary_dataset_format:
        candidates = filter_model_presets_by_dataset_format(
            candidates,
            primary_dataset_format,
        )
    for candidate in candidates:
        candidate_patch = candidate.get("patch")
        candidate_dataset = (
            candidate_patch.get("dataset")
            if isinstance(candidate_patch, dict)
            else None
        )
        if not isinstance(candidate_dataset, dict):
            continue
        enriched_dataset = fill_missing_nested_values(
            enriched_dataset,
            candidate_dataset,
        )
    enriched_patch["dataset"] = enriched_dataset

    for key in DATASET_CLASS_METADATA_KEYS:
        enriched_dataset.pop(key, None)
        enriched_patch.pop(key, None)

    selected_class_metadata: tuple[str, Any] | None = None
    for metadata_key in ("classes_file_path", "class_names"):
        for candidate in candidates:
            candidate_patch = candidate.get("patch")
            if not isinstance(candidate_patch, dict):
                continue
            candidate_dataset = candidate_patch.get("dataset")
            candidate_value = (
                candidate_dataset.get(metadata_key)
                if isinstance(candidate_dataset, dict)
                else None
            )
            if candidate_value in (None, "", [], {}):
                candidate_value = candidate_patch.get(metadata_key)
            if candidate_value not in (None, "", [], {}):
                selected_class_metadata = (
                    metadata_key,
                    deep_copy_data(candidate_value),
                )
                break
        if selected_class_metadata is not None:
            break

    if selected_class_metadata is not None:
        metadata_key, metadata_value = selected_class_metadata
        enriched_dataset[metadata_key] = metadata_value

    return enriched_preset


def restore_dataset_class_metadata_from_preset(
    config: dict[str, Any],
    use_case: str | None,
    framework: str | None,
    operation_mode: str | None,
) -> dict[str, Any]:
    dataset_config = config.get("dataset")
    if not isinstance(dataset_config, dict):
        return config

    selected_dataset_name = get_config_string_value(
        config,
        ("dataset", "dataset_name"),
    )
    selected_subset_name = get_config_string_value(
        config,
        ("dataset", "dataset_subsetname"),
    )
    if (
        use_case == "object_detection"
        and selected_dataset_name.strip().lower() == "coco"
        and selected_subset_name.strip().lower() in {"", "person"}
    ):
        next_config = deep_copy_data(config)
        next_dataset_config = next_config.get("dataset")
        if isinstance(next_dataset_config, dict):
            for key in DATASET_CLASS_METADATA_KEYS:
                next_dataset_config.pop(key, None)
            next_dataset_config["class_names"] = (
                ["person"]
                if selected_subset_name.strip().lower() == "person"
                else list(OBJECT_DETECTION_COCO_CLASS_NAMES)
            )
        for key in DATASET_CLASS_METADATA_KEYS:
            next_config.pop(key, None)
        return next_config

    if any(
        dataset_config.get(key) not in (None, "", [], {})
        for key in DATASET_CLASS_METADATA_KEYS
    ):
        return config

    if not selected_dataset_name or is_custom_dataset_name(
        selected_dataset_name
    ):
        return config

    preset = get_exact_dataset_model_preset(
        use_case,
        framework,
        operation_mode,
        get_config_string_value(config, ("model", "model_name")),
        selected_dataset_name,
        get_config_input_shape_option_value(config),
        get_config_string_value(config, ("dataset", "format")),
    )
    if not isinstance(preset, dict):
        return config
    preset_patch = preset.get("patch")
    if not isinstance(preset_patch, dict):
        return config
    preset_dataset = preset_patch.get("dataset")
    if not isinstance(preset_dataset, dict):
        return config

    metadata_key = next(
        (
            key
            for key in ("classes_file_path", "class_names")
            if preset_dataset.get(key) not in (None, "", [], {})
        ),
        None,
    )
    if metadata_key is None:
        return config

    next_config = deep_copy_data(config)
    dataset_config = next_config.get("dataset")
    for key in DATASET_CLASS_METADATA_KEYS:
        dataset_config.pop(key, None)
    dataset_config[metadata_key] = deep_copy_data(
        preset_dataset[metadata_key]
    )
    return next_config


def apply_model_preset_guidance(
    config: dict[str, Any],
    preset: dict[str, Any] | None,
    overwrite_existing: bool = False,
    preserve_model_input_shape: bool = False,
    preserve_dataset_name: bool = False,
    allowed_top_level_keys: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    if not preset:
        return config

    preset_patch = preset.get("patch")
    if not isinstance(preset_patch, dict):
        return config
    preset_patch = filter_preset_patch_to_allowed_sections(
        preset_patch,
        allowed_top_level_keys,
    )

    next_config = prune_config_to_allowed_top_level_keys(
        deep_copy_data(config),
        allowed_top_level_keys,
    )

    model_patch = preset_patch.get("model")
    if isinstance(model_patch, dict):
        next_config.setdefault("model", {})
        if not isinstance(next_config.get("model"), dict):
            next_config["model"] = {}
        if (
            not preserve_model_input_shape
            and model_patch.get("input_shape") not in (None, "")
        ):
            next_config["model"]["input_shape"] = deep_copy_data(
                model_patch["input_shape"]
            )
        if model_patch.get("model_precision") not in (None, "") and (
            overwrite_existing
            or next_config["model"].get("model_precision") in (None, "")
        ):
            next_config["model"]["model_precision"] = str(
                model_patch["model_precision"]
            )

    dataset_patch = preset_patch.get("dataset")
    if isinstance(dataset_patch, dict):
        selected_dataset_name = get_config_string_value(
            next_config,
            ("dataset", "dataset_name"),
        )
        if not overwrite_existing:
            dataset_patch = filter_dataset_patch_to_existing_keys(
                next_config.get("dataset"),
                dataset_patch,
            )
        next_config["dataset"] = apply_section_preset_patch(
            next_config.get("dataset"),
            dataset_patch,
            overwrite_existing,
        )
        if preserve_dataset_name and selected_dataset_name:
            next_config.setdefault("dataset", {})
            if isinstance(next_config.get("dataset"), dict):
                next_config["dataset"]["dataset_name"] = (
                    selected_dataset_name
                )

    if "class_names" in preset_patch:
        if overwrite_existing:
            next_config["class_names"] = deep_copy_data(
                preset_patch.get("class_names")
            )
        else:
            next_config["class_names"] = fill_missing_nested_values(
                next_config.get("class_names"),
                preset_patch.get("class_names"),
            )

    if "classes_file_path" in preset_patch:
        if overwrite_existing:
            next_config["classes_file_path"] = deep_copy_data(
                preset_patch.get("classes_file_path")
            )
        else:
            next_config["classes_file_path"] = fill_missing_nested_values(
                next_config.get("classes_file_path"),
                preset_patch.get("classes_file_path"),
            )

    preprocessing_patch = preset_patch.get("preprocessing")
    if isinstance(preprocessing_patch, dict):
        next_config["preprocessing"] = apply_section_preset_patch(
            next_config.get("preprocessing"),
            preprocessing_patch,
            overwrite_existing,
        )

    quantization_patch = preset_patch.get("quantization")
    if isinstance(quantization_patch, dict):
        next_config["quantization"] = apply_section_preset_patch(
            next_config.get("quantization"),
            quantization_patch,
            overwrite_existing,
        )

    return next_config


def reset_dataset_section_to_name(
    config: dict[str, Any],
    selected_dataset_name: str,
) -> None:
    config["dataset"] = {"dataset_name": selected_dataset_name}
    config.pop("class_names", None)
    config.pop("classes_file_path", None)


def apply_object_detection_voc_dataset_schema(
    config: dict[str, Any],
    use_case: str | None,
    framework: str | None,
    operation_mode: str | None,
    force: bool = False,
) -> dict[str, Any]:
    if (
        use_case != "object_detection"
        or normalize_catalog_framework(framework) != "tensorflow"
        or get_config_string_value(config, ("dataset", "dataset_name"))
        != "voc"
        or get_config_string_value(config, ("dataset", "format")) != "voc"
    ):
        return config

    current_dataset = config.get("dataset")
    if not isinstance(current_dataset, dict):
        return config

    normalized_mode = str(operation_mode or "").strip().lower()
    needs_training_paths = (
        normalized_mode == "training"
        or normalized_mode.startswith("chain_t")
    )
    needs_evaluation_paths = (
        normalized_mode == "evaluation"
        or (
            normalized_mode.startswith("chain_")
            and "e" in normalized_mode.removeprefix("chain_")
        )
    )
    needs_quantization_paths = (
        normalized_mode == "quantization"
        or (
            normalized_mode.startswith("chain_")
            and "q" in normalized_mode.removeprefix("chain_")
        )
    )
    required_split_fields = []
    if needs_training_paths:
        required_split_fields.append("train_split")
    if needs_evaluation_paths:
        required_split_fields.append("test_split")
    if needs_quantization_paths:
        required_split_fields.append("quantization_path")
    if not force and all(
        current_dataset.get(field_name) not in (None, "")
        for field_name in required_split_fields
    ):
        return config

    training_template = load_cached_yaml_file(
        str(
            ROOT_DIR
            / "object_detection"
            / "config_file_examples"
            / "training_config_pascal_voc.yaml"
        )
    ).get("dataset", {})
    evaluation_template = load_cached_yaml_file(
        str(
            ROOT_DIR
            / "object_detection"
            / "config_file_examples"
            / "evaluation_config_pascal_voc.yaml"
        )
    ).get("dataset", {})
    if not isinstance(training_template, dict) or not isinstance(
        evaluation_template,
        dict,
    ):
        return config

    next_dataset = {
        "dataset_name": "voc",
        "dataset_subsetname": current_dataset.get(
            "dataset_subsetname",
            "",
        ),
        "format": "voc",
        "class_names": deep_copy_data(
            current_dataset.get(
                "class_names",
                training_template.get("class_names", ["person"]),
            )
        ),
        "exclude_unlabeled": training_template.get(
            "exclude_unlabeled",
            True,
        ),
        "download_data": training_template.get("download_data", False),
    }
    if needs_training_paths:
        for field_name in (
            "train_images_path",
            "train_annotations_path",
            "train_split",
            "val_images_path",
            "val_annotations_path",
            "val_split",
        ):
            next_dataset[field_name] = deep_copy_data(
                training_template.get(field_name, "")
            )
    if needs_evaluation_paths:
        for field_name in (
            "test_images_path",
            "test_annotations_path",
            "test_split",
        ):
            next_dataset[field_name] = deep_copy_data(
                evaluation_template.get(field_name, "")
            )
    if needs_quantization_paths:
        next_dataset["quantization_path"] = deep_copy_data(
            training_template.get("train_images_path", "")
        )
        next_dataset["quantization_split"] = 0.05

    next_config = deep_copy_data(config)
    next_config["dataset"] = next_dataset
    return next_config


def apply_react_dynamic_config_guidance(
    config: dict[str, Any],
    use_case: str | None,
    framework: str | None,
    operation_mode: str | None,
    changed_path: str | None,
) -> dict[str, Any]:
    if not isinstance(config, dict) or not changed_path:
        return config

    next_config = deep_copy_data(config)
    if (
        str(operation_mode or "").strip().lower() == "deployment"
        and changed_path
        in {
            "deployment.hardware_setup.serie",
            "deployment.hardware_setup.board",
        }
    ):
        return normalize_deployment_hardware_selection(
            next_config,
            str(use_case or ""),
            str(framework or ""),
        )

    if (
        use_case == "object_detection"
        and normalize_catalog_framework(framework) == "tensorflow"
        and changed_path
        in {
            "model.model_type",
            "model.model_name",
            "model.model_precision",
            "model.input_shape",
            "dataset.dataset_name",
            "dataset.format",
        }
    ):
        return apply_object_detection_voc_dataset_schema(
            next_config,
            use_case,
            framework,
            operation_mode,
        )
    allowed_template_keys = get_operation_mode_template_top_level_keys(
        use_case,
        framework,
        operation_mode,
    )

    if changed_path == "model.model_type":
        selected_model_type = get_config_string_value(
            next_config,
            ("model", "model_type"),
        )
        model_type_template = find_model_type_operation_template(
            use_case,
            framework,
            str(operation_mode or ""),
            selected_model_type,
        )
        if model_type_template is not None:
            next_config = deep_copy_data(
                load_cached_yaml_file(str(model_type_template))
            )
            next_config["operation_mode"] = operation_mode
        model_type_presets = filter_model_presets_by_model_type(
            get_model_presets_for_context(
                use_case,
                framework,
                operation_mode,
            ),
            selected_model_type,
        )
        if not model_type_presets:
            model_type_presets = filter_model_presets_by_model_type(
                get_model_presets_for_framework(use_case, framework),
                selected_model_type,
            )
        compatible_model_names = {
            str(preset.get("model_name", "")).strip()
            for preset in model_type_presets
            if str(preset.get("model_name", "")).strip()
        }
        current_model_name = get_config_string_value(
            next_config,
            ("model", "model_name"),
        )
        if (
            compatible_model_names
            and current_model_name not in compatible_model_names
        ):
            next_config.setdefault("model", {})
            if isinstance(next_config.get("model"), dict):
                next_config["model"]["model_name"] = sorted(
                    compatible_model_names
                )[0]
        return apply_react_dynamic_config_guidance(
            next_config,
            use_case,
            framework,
            operation_mode,
            "model.model_name",
        )

    if changed_path == "model.model_name":
        selected_model_name = get_config_string_value(
            next_config,
            ("model", "model_name"),
        )
        if not selected_model_name:
            return next_config

        model_presets = get_model_presets_for_framework(use_case, framework)
        model_specific_presets = filter_model_presets_by_model_name(
            model_presets,
            selected_model_name,
        )
        selected_model_type = get_config_string_value(
            next_config,
            ("model", "model_type"),
        )
        model_type_template = find_model_type_operation_template(
            str(use_case or ""),
            str(framework or ""),
            str(operation_mode or ""),
            selected_model_type,
        )
        if model_type_template is not None:
            family_template = deep_copy_data(
                load_cached_yaml_file(str(model_type_template))
            )
            expected_training = family_template.get("training")
            current_training = next_config.get("training")
            training_schema_is_incomplete = (
                isinstance(expected_training, dict)
                and (
                    not isinstance(current_training, dict)
                    or not set(expected_training).issubset(
                        current_training
                    )
                )
            )
            if training_schema_is_incomplete:
                next_config = family_template
                next_config["operation_mode"] = operation_mode
                model_config = next_config.get("model")
                if isinstance(model_config, dict):
                    model_config["model_name"] = selected_model_name
                    model_config["model_type"] = selected_model_type
        dataset_options = build_dataset_options(
            model_specific_presets,
            get_supported_dataset_names_for_context(
                use_case,
                framework,
                operation_mode,
            ),
        )
        current_dataset_name = get_config_string_value(
            next_config,
            ("dataset", "dataset_name"),
        )
        current_dataset_config = next_config.get("dataset")
        preserved_dataset_config = (
            {
                key: deep_copy_data(value)
                for key, value in current_dataset_config.items()
                if key not in DATASET_CLASS_METADATA_KEYS
            }
            if isinstance(current_dataset_config, dict)
            else {}
        )
        supported_dataset_names = {
            str(option.get("value", "")).strip().lower()
            for option in dataset_options
            if str(option.get("value", "")).strip()
        }
        current_dataset_is_supported = (
            is_custom_dataset_name(current_dataset_name)
            or current_dataset_name.strip().lower()
            in supported_dataset_names
        )
        selected_dataset_name = current_dataset_name

        if dataset_options and not current_dataset_is_supported:
            next_config.setdefault("dataset", {})
            if not isinstance(next_config.get("dataset"), dict):
                next_config["dataset"] = {}
            selected_dataset_name = str(
                dataset_options[0].get("value", "")
            )
            next_config["dataset"]["dataset_name"] = selected_dataset_name

        dataset_presets = filter_model_presets_by_dataset_name(
            model_specific_presets,
            selected_dataset_name,
        )
        input_shape_options = build_input_shape_options(
            dataset_presets,
            framework,
        )
        if not input_shape_options:
            input_shape_options = build_input_shape_options(
                model_specific_presets,
                framework,
            )

        selected_input_shape = get_config_input_shape_option_value(
            next_config
        )
        if not (
            use_case in {*TSAI_USE_CASES, "human_activity_recognition"}
            and operation_mode in TRAINING_OPERATION_MODES
        ):
            selected_input_shape = resolve_input_shape_option_value(
                selected_input_shape,
                input_shape_options,
            )
            assign_input_shape_value(next_config, selected_input_shape)
        if not is_custom_dataset_name(selected_dataset_name):
            reset_dataset_section_to_name(next_config, selected_dataset_name)
            selected_dataset_formats = get_dataset_formats_for_context(
                use_case,
                framework,
                selected_dataset_name,
            )
            preserved_dataset_format = str(
                preserved_dataset_config.get("format", "")
            )
            selected_dataset_format = (
                preserved_dataset_format
                if preserved_dataset_format in selected_dataset_formats
                else selected_dataset_formats[0]
                if selected_dataset_formats
                else ""
            )
            if selected_dataset_format:
                next_config["dataset"]["format"] = (
                    selected_dataset_format
                )
        preferred_preset = get_exact_dataset_model_preset(
            use_case,
            framework,
            operation_mode,
            selected_model_name,
            selected_dataset_name,
            selected_input_shape,
            get_config_string_value(
                next_config,
                ("dataset", "format"),
            ),
        )
        if not preferred_preset:
            if current_dataset_is_supported and preserved_dataset_config:
                dataset_config = next_config.get("dataset")
                next_config["dataset"] = merge_nested(
                    dataset_config
                    if isinstance(dataset_config, dict)
                    else {},
                    preserved_dataset_config,
                )
                next_config["dataset"]["dataset_name"] = (
                    selected_dataset_name
                )
            return next_config

        next_config = apply_model_preset_guidance(
            next_config,
            preferred_preset,
            overwrite_existing=True,
            preserve_model_input_shape=True,
            preserve_dataset_name=True,
            allowed_top_level_keys=allowed_template_keys,
        )
        if current_dataset_is_supported and preserved_dataset_config:
            guided_dataset_config = next_config.get("dataset")
            next_config["dataset"] = merge_nested(
                guided_dataset_config
                if isinstance(guided_dataset_config, dict)
                else {},
                preserved_dataset_config,
            )
            next_config["dataset"]["dataset_name"] = selected_dataset_name
        return next_config

    if changed_path == "dataset.dataset_name":
        selected_dataset_name = get_config_string_value(
            next_config,
            ("dataset", "dataset_name"),
        )
        if not selected_dataset_name:
            return next_config

        if use_case == "time_series_regression":
            return apply_time_series_regression_dataset_schema(
                next_config,
                str(operation_mode or ""),
            )

        if use_case == "hand_posture":
            dataset_config = next_config.setdefault("dataset", {})
            if not isinstance(dataset_config, dict):
                dataset_config = {}
                next_config["dataset"] = dataset_config
            dataset_config["dataset_name"] = selected_dataset_name
            dataset_config["dataset_subsetname"] = "8classes"
            return next_config

        if is_custom_dataset_name(selected_dataset_name):
            next_config["dataset"] = build_custom_dataset_section(
                use_case,
                framework,
                operation_mode,
            )
            return next_config

        template_config, _ = prepare_template(
            str(use_case or ""),
            str(framework or ""),
            str(operation_mode or ""),
        )
        model_type_template = find_model_type_operation_template(
            str(use_case or ""),
            str(framework or ""),
            str(operation_mode or ""),
            get_config_string_value(
                next_config,
                ("model", "model_type"),
            ),
        )
        if model_type_template is not None:
            template_config = deep_copy_data(
                load_cached_yaml_file(str(model_type_template))
            )
        template_dataset = template_config.get("dataset")
        template_dataset_name = get_config_string_value(
            template_config,
            ("dataset", "dataset_name"),
        )
        if (
            isinstance(template_dataset, dict)
            and selected_dataset_name.lower()
            == template_dataset_name.lower()
        ):
            next_config["dataset"] = deep_copy_data(template_dataset)
            return apply_object_detection_voc_dataset_schema(
                next_config,
                use_case,
                framework,
                operation_mode,
                force=True,
            )

        reset_dataset_section_to_name(next_config, selected_dataset_name)
        selected_dataset_formats = get_dataset_formats_for_context(
            use_case,
            framework,
            selected_dataset_name,
        )
        selected_dataset_format = (
            selected_dataset_formats[0]
            if selected_dataset_formats
            else ""
        )
        if selected_dataset_format:
            next_config["dataset"]["format"] = selected_dataset_format

        current_model_name = get_config_string_value(
            next_config,
            ("model", "model_name"),
        )
        model_specific_presets = filter_model_presets_by_model_name(
            get_model_presets_for_framework(use_case, framework),
            current_model_name,
        )
        selected_input_shape = get_config_input_shape_option_value(
            next_config
        )
        preferred_preset = get_exact_dataset_model_preset(
            use_case,
            framework,
            operation_mode,
            current_model_name,
            selected_dataset_name,
            selected_input_shape,
            selected_dataset_format,
        )
        if not preferred_preset:
            if use_case == "image_classification" and isinstance(
                template_dataset,
                dict,
            ):
                next_dataset = blank_template_value(template_dataset)
                next_dataset["dataset_name"] = selected_dataset_name
                next_config["dataset"] = next_dataset
            return apply_object_detection_voc_dataset_schema(
                next_config,
                use_case,
                framework,
                operation_mode,
                force=True,
            )

        next_config = apply_model_preset_guidance(
            next_config,
            preferred_preset,
            overwrite_existing=True,
            preserve_model_input_shape=True,
            preserve_dataset_name=True,
            allowed_top_level_keys=allowed_template_keys,
        )
        return apply_object_detection_voc_dataset_schema(
            next_config,
            use_case,
            framework,
            operation_mode,
            force=True,
        )

    if changed_path == "dataset.format":
        selected_dataset_name = get_config_string_value(
            next_config,
            ("dataset", "dataset_name"),
        )
        selected_dataset_format = get_config_string_value(
            next_config,
            ("dataset", "format"),
        )
        preferred_preset = get_exact_dataset_model_preset(
            use_case,
            framework,
            operation_mode,
            get_config_string_value(
                next_config,
                ("model", "model_name"),
            ),
            selected_dataset_name,
            get_config_input_shape_option_value(next_config),
            selected_dataset_format,
        )
        if not preferred_preset:
            return apply_object_detection_voc_dataset_schema(
                next_config,
                use_case,
                framework,
                operation_mode,
                force=True,
            )
        next_config = apply_model_preset_guidance(
            next_config,
            preferred_preset,
            overwrite_existing=True,
            preserve_model_input_shape=True,
            preserve_dataset_name=True,
            allowed_top_level_keys=allowed_template_keys,
        )
        return apply_object_detection_voc_dataset_schema(
            next_config,
            use_case,
            framework,
            operation_mode,
            force=True,
        )

    if changed_path == "model.input_shape":
        selected_input_shape = get_config_input_shape_option_value(next_config)
        current_model_name = get_config_string_value(
            next_config,
            ("model", "model_name"),
        )
        current_dataset_name = get_config_string_value(
            next_config,
            ("dataset", "dataset_name"),
        )
        preferred_preset = get_exact_dataset_model_preset(
            use_case,
            framework,
            operation_mode,
            current_model_name,
            current_dataset_name,
            selected_input_shape,
            get_config_string_value(
                next_config,
                ("dataset", "format"),
            ),
        )
        if not preferred_preset:
            return next_config

        return apply_model_preset_guidance(
            next_config,
            preferred_preset,
            overwrite_existing=True,
            preserve_model_input_shape=True,
            preserve_dataset_name=True,
            allowed_top_level_keys=allowed_template_keys,
        )

    return next_config


def build_model_name_options(
    model_presets: list[dict[str, Any]],
    model_catalog: list[dict[str, Any]] | None = None,
    use_case: str | None = None,
) -> list[dict[str, str]]:
    """Build sorted model dropdown options from allowlists or presets."""

    del model_catalog

    supported_model_names = SUPPORTED_MODEL_NAMES_BY_USE_CASE.get(
        str(use_case or "")
    )
    if supported_model_names is not None:
        return [
            {"label": model_name, "value": model_name}
            for model_name in supported_model_names
        ]

    model_names: set[str] = set()
    options: list[dict[str, str]] = []

    for preset in model_presets:
        model_name = str(preset.get("model_name", "")).strip()
        if not model_name:
            continue

        model_names.add(model_name)

    for model_name in sorted(model_names):
        options.append({"label": model_name, "value": model_name})

    return options


def build_dataset_options(
    model_presets: list[dict[str, Any]],
    additional_dataset_names: list[str] | None = None,
) -> list[dict[str, str]]:
    preset_dataset_names = {
        "coco"
        if dataset_name.lower() in {"darknet", "darknet_yolo"}
        else "voc"
        if dataset_name.lower() == "voc_yolod"
        else dataset_name
        for preset in model_presets
        if (dataset_name := str(preset.get("dataset_name", "")).strip())
        and dataset_name.lower() != "custom"
    }
    dataset_names = sorted(
        preset_dataset_names
        | {
            str(dataset_name).strip()
            for dataset_name in additional_dataset_names or []
            if str(dataset_name).strip()
            and str(dataset_name).strip().lower() != "custom"
        }
    )
    return [
        {"label": dataset_name, "value": dataset_name}
        for dataset_name in dataset_names
    ]


def build_pretrained_dataset_options(
    model_presets: list[dict[str, Any]],
) -> list[dict[str, str]]:
    pretrained_dataset_names = sorted(
        {
            str(preset.get("pretrained_dataset_name", "")).strip()
            for preset in model_presets
            if str(preset.get("pretrained_dataset_name", "")).strip()
        }
    )
    return [
        {"label": dataset_name, "value": dataset_name}
        for dataset_name in pretrained_dataset_names
    ]


def build_trainer_name_options(
    model_presets: list[dict[str, Any]],
) -> list[dict[str, str]]:
    trainer_names = sorted(
        {
            str(preset.get("trainer_name", "")).strip()
            for preset in model_presets
            if str(preset.get("trainer_name", "")).strip()
        }
    )
    return [
        {"label": trainer_name, "value": trainer_name}
        for trainer_name in trainer_names
    ]


def get_supported_dataset_names_for_context(
    use_case: str | None,
    framework: str | None,
    operation_mode: str | None,
) -> list[str] | None:
    if use_case == "image_classification":
        return discover_registered_dataset_names(use_case, framework)

    supported_names = SUPPORTED_DATASET_NAMES_BY_USE_CASE.get(
        str(use_case or "")
    )
    if use_case == "time_series_classification" and supported_names is not None:
        return [name.lower() for name in supported_names]
    if supported_names is not None and (
        use_case not in TSAI_USE_CASES
        or use_case == "time_series_regression"
        or operation_mode in TRAINING_OPERATION_MODES
    ):
        return list(supported_names)
    if operation_mode in TRAINING_OPERATION_MODES:
        return discover_registered_dataset_names(use_case, framework)
    return None


@lru_cache(maxsize=None)
def discover_tsai_trainable_model_names(use_case: str) -> list[str]:
    if use_case not in TSAI_USE_CASES:
        return []

    models_path = (
        ROOT_DIR
        / use_case
        / "tsai_adapter"
        / "src"
        / "models"
        / "models.py"
    )
    try:
        models_tree = ast.parse(models_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        return []

    registry_names = {
        "_STANDARD_MODEL_SPECS",
        "_MODEL_VARIANTS",
        "_CUSTOM_MODEL_SPECS",
    }
    model_names: set[str] = set()
    for node in models_tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(
            node.value,
            ast.Dict,
        ):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id in registry_names
            for target in node.targets
        ):
            continue
        for key in node.value.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                model_names.add(key.value)

    return sorted(model_names)


@lru_cache(maxsize=None)
def discover_registered_dataset_names(
    use_case: str | None,
    framework: str | None,
) -> list[str]:
    if not use_case or not framework:
        return []

    normalized_framework = normalize_catalog_framework(framework)
    framework_dirs = (
        FRAMEWORK_DIR_NAMES["pytorch"]
        if normalized_framework == "pytorch"
        else ["tf", "tensorflow"]
    )
    dataset_names: set[str] = set()
    for framework_dir in framework_dirs:
        datasets_dir = (
            ROOT_DIR / use_case / framework_dir / "wrappers" / "datasets"
        )
        if not datasets_dir.is_dir():
            continue
        for dataset_path in datasets_dir.glob("*.py"):
            try:
                dataset_tree = ast.parse(
                    dataset_path.read_text(encoding="utf-8")
                )
            except (OSError, SyntaxError, UnicodeError):
                continue
            for node in ast.walk(dataset_tree):
                if not isinstance(node, ast.Call):
                    continue
                for keyword in node.keywords:
                    if (
                        keyword.arg == "dataset_name"
                        and isinstance(keyword.value, ast.Constant)
                        and isinstance(keyword.value.value, str)
                    ):
                        dataset_name = keyword.value.value.strip()
                        if dataset_name:
                            dataset_names.add(
                                "custom"
                                if dataset_name == "custom_dataset"
                                else dataset_name
                            )
    return sorted(dataset_names)


def is_input_shape_layout_compatible(
    shape_signature: tuple[str, ...],
    framework: str | None,
) -> bool:
    normalized_framework = normalize_catalog_framework(framework)
    if len(shape_signature) != 3:
        return True

    first_dim = str(shape_signature[0]).strip()
    last_dim = str(shape_signature[-1]).strip()
    channel_dims = {"1", "3", "4"}

    if normalized_framework == "tensorflow":
        return last_dim in channel_dims
    if normalized_framework == "pytorch":
        return first_dim in channel_dims
    return True


def build_input_shape_options(
    model_presets: list[dict[str, Any]],
    framework: str | None = None,
) -> list[dict[str, str]]:
    seen_shapes: set[str] = set()
    options: list[dict[str, str]] = []

    for preset in model_presets:
        shape_signature = normalize_shape_signature(preset.get("input_shape"))
        if not shape_signature:
            continue
        if not is_input_shape_layout_compatible(
            shape_signature,
            framework,
        ):
            continue

        shape_value = format_shape_option_value(shape_signature)
        if not shape_value or shape_value in seen_shapes:
            continue

        seen_shapes.add(shape_value)
        options.append(
            {
                "label": format_shape_label(shape_signature),
                "value": shape_value,
            }
        )

    return sorted(options, key=lambda option: option.get("label", ""))


def get_config_input_shape_option_value(
    config: dict[str, Any] | None,
) -> str:
    current_value: Any = config
    for part in ("model", "input_shape"):
        if not isinstance(current_value, dict):
            return ""
        current_value = current_value.get(part)

    return format_shape_option_value(normalize_shape_signature(current_value))


def get_config_string_value(
    config: dict[str, Any] | None,
    path_parts: tuple[str, ...],
) -> str:
    current_value: Any = config
    for part in path_parts:
        if not isinstance(current_value, dict):
            return ""
        current_value = current_value.get(part)

    return (
        str(current_value).strip()
        if current_value not in (None, "")
        else ""
    )


def get_config_value(
    config: dict[str, Any] | None,
    path_parts: tuple[str, ...],
) -> Any:
    current_value: Any = config
    for part in path_parts:
        if not isinstance(current_value, dict):
            return None
        current_value = current_value.get(part)

    return current_value


def ensure_current_select_option(
    options: list[dict[str, str]],
    current_value: str | None,
) -> list[dict[str, str]]:
    if not current_value:
        return options

    if any(option.get("value") == current_value for option in options):
        return options

    return [{"label": current_value, "value": current_value}] + options


def build_template_bound_select_options(
    template_config: dict[str, Any] | None,
    path_parts: tuple[str, ...],
    current_value: Any = None,
) -> list[dict[str, Any]] | None:
    template_value = get_config_value(template_config, path_parts)
    if template_value in (None, ""):
        return None

    field_key = ".".join(path_parts)
    normalized_template_value = normalize_select_field_value(
        field_key,
        template_value,
    )
    options = [
        {
            "label": str(normalized_template_value),
            "value": normalized_template_value,
        }
    ]

    normalized_current_value = normalize_select_field_value(
        field_key,
        current_value,
    )
    if normalized_current_value in (None, ""):
        return options

    if any(
        option.get("value") == normalized_current_value
        for option in options
    ):
        return options

    return [
        {
            "label": str(normalized_current_value),
            "value": normalized_current_value,
        },
        *options,
    ]


def has_select_option(
    options: list[dict[str, str]],
    current_value: str | None,
) -> bool:
    if not current_value:
        return False

    return any(option.get("value") == current_value for option in options)


def normalize_select_field_value(field_key: str, value: Any) -> Any:
    if field_key == "model.input_shape":
        return format_shape_option_value(normalize_shape_signature(value))
    if isinstance(value, (list, tuple)):
        return stringify_value(value)
    return value


def ensure_current_model_name_option(
    options: list[dict[str, str]],
    config: dict[str, Any] | None,
    use_case: str | None = None,
) -> list[dict[str, str]]:
    current_model_name = get_config_string_value(
        config,
        ("model", "model_name"),
    )
    supported_model_names = SUPPORTED_MODEL_NAMES_BY_USE_CASE.get(
        str(use_case or "")
    )
    if (
        supported_model_names is not None
        and current_model_name not in supported_model_names
    ):
        return options

    return ensure_current_select_option(
        options,
        current_model_name,
    )


def validate_supported_model_name(
    config: dict[str, Any],
    use_case: str,
) -> str | None:
    supported_model_names = SUPPORTED_MODEL_NAMES_BY_USE_CASE.get(use_case)
    if supported_model_names is None:
        return None

    model_name = get_config_string_value(config, ("model", "model_name"))
    if not model_name or model_name in supported_model_names:
        return None

    allowed_values = ", ".join(supported_model_names)
    return (
        f"Unsupported value '{model_name}' for `model.model_name`. "
        f"Allowed values for {use_case}: {allowed_values}."
    )


def build_model_name_help_text(
    use_case: str | None,
    framework: str | None,
    operation_mode: str | None,
    model_presets: list[dict[str, Any]],
    model_catalog: list[dict[str, Any]] | None = None,
) -> str | None:
    if not use_case or not framework:
        return None

    catalog_labels = summarize_labels(
        sorted(
            {
                str(entry.get("label", "")).strip()
                for entry in model_catalog or []
                if str(entry.get("label", "")).strip()
            }
        ),
        max_items=8,
    )

    unique_model_count = len(
        build_model_name_options(model_presets, model_catalog, use_case)
    )
    if not unique_model_count:
        help_text = (
            "This dropdown is supposed to appear here in model > model_name, "
            f"but 0 model preset was detected for {framework}."
        )
        if catalog_labels:
            help_text = f"{help_text} Expected catalog: {catalog_labels}."
        help_text = (
            f"{help_text} Check that the SQLite catalog contains "
            "checkpoint configs for this use case and framework."
        )
        return help_text

    family_count = len(
        {
            str(preset.get("family", "")).strip()
            for preset in model_presets
            if str(preset.get("family", "")).strip()
        }
    )
    sample_model_names = summarize_labels(
        [
            option.get("value", "")
            for option in build_model_name_options(
                model_presets,
                model_catalog,
                use_case,
            )
        ]
    )

    direct_mode_preset_count = len(
        get_model_presets_for_context(use_case, framework, operation_mode)
    )
    if direct_mode_preset_count:
        help_text = (
            f"{unique_model_count} model name(s) across {family_count} "
            f"families detected for {framework}. "
            f"{direct_mode_preset_count} presets also match the current "
            f"mode {operation_mode}. Type a family or model name to filter."
        )
        if catalog_labels:
            help_text = f"{help_text} Catalog: {catalog_labels}."
        if sample_model_names:
            help_text = f"{help_text} Examples: {sample_model_names}."
        return help_text

    help_text = (
        f"{unique_model_count} model name(s) across {family_count} "
        f"families detected for {framework}. "
        f"No exact preset was found for the current mode {operation_mode}, "
        "so the list is guided by framework only. Type a family or model "
        "name to filter."
    )
    if catalog_labels:
        help_text = f"{help_text} Catalog: {catalog_labels}."
    if sample_model_names:
        help_text = f"{help_text} Examples: {sample_model_names}."
    return help_text


def build_dataset_name_help_text(
    selected_model_name: str | None,
    dataset_options: list[dict[str, str]],
) -> str | None:
    suggested_datasets = [
        str(option.get("value", ""))
        for option in dataset_options
        if option.get("value")
    ]
    if not selected_model_name:
        return None

    if not suggested_datasets:
        return "No dataset preset was discovered for this model."

    return None


def build_input_shape_help_text(
    selected_model_name: str | None,
    input_shape_options: list[dict[str, str]],
) -> str | None:
    available_shapes = [
        str(option.get("label", "")).strip()
        for option in input_shape_options
        if str(option.get("value", "")).strip()
    ]
    if not selected_model_name:
        return None

    if not available_shapes:
        return "No input shape preset was discovered for this model."

    return None


def is_port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return sock.connect_ex(("127.0.0.1", port)) != 0


def get_available_port(start_port: int, max_attempts: int = 20) -> int:
    for offset in range(max_attempts):
        candidate_port = start_port + offset
        if is_port_available(candidate_port):
            return candidate_port

    raise RuntimeError(
        f"No available port found between {start_port} and "
        f"{start_port + max_attempts - 1}."
    )


def get_lan_ip_address() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return str(sock.getsockname()[0])
    except OSError:
        return None


def infer_framework_from_config(
    config: dict[str, Any],
    available_frameworks: list[str],
) -> str:
    normalized_available = normalize_catalog_frameworks(
        available_frameworks
    )
    model_name = get_config_string_value(
        config,
        ("model", "model_name"),
    ).lower()
    if re.search(r"(?:^|[_-])(?:pt|torch)(?:$|[_-])", model_name):
        inferred_framework = "pytorch"
    elif re.search(r"(?:^|[_-])(?:tf|tensorflow|keras)(?:$|[_-])", model_name):
        inferred_framework = "tensorflow"
    else:
        inferred_framework = ""

    if inferred_framework in normalized_available:
        return inferred_framework
    if "tensorflow" in normalized_available:
        return "tensorflow"
    return normalized_available[0]


def inject_ui_only_fields(
    config: dict[str, Any],
    use_case: str,
    framework: str,
) -> dict[str, Any]:
    ui_config: dict[str, Any] = {}
    framework_inserted = False

    for key, value in config.items():
        ui_config[key] = value
        if (
            key == "operation_mode"
            and use_case_has_framework_selector(use_case)
            and not framework_inserted
        ):
            ui_config["framework"] = framework
            framework_inserted = True

    if use_case_has_framework_selector(use_case) and not framework_inserted:
        ui_config["framework"] = framework

    model_config = ui_config.get("model")
    if isinstance(model_config, dict):
        model_config = deep_copy_data(model_config)
        model_config.setdefault("model_name", "")
        model_config.setdefault("model_path", "")
        if should_inject_pretrained_dataset_field(
            use_case,
            get_config_string_value(config, ("operation_mode",)),
        ):
            model_config.setdefault("pretrained_dataset_name", "")
        if should_inject_model_pretrained_field(
            use_case,
            framework,
            get_config_string_value(config, ("operation_mode",)),
        ):
            model_config.setdefault("pretrained", False)
        ui_config["model"] = model_config

    return ui_config


def should_inject_pretrained_dataset_field(
    use_case: str,
    operation_mode: str,
) -> bool:
    return (
        use_case == "object_detection"
        or operation_mode.strip().lower()
        in PRETRAINED_DATASET_UI_MODES.get(use_case, set())
    )


def should_inject_model_pretrained_field(
    use_case: str,
    framework: str,
    operation_mode: str,
) -> bool:
    return (
        use_case == "semantic_segmentation"
        and normalize_catalog_framework(framework) == "tensorflow"
        and operation_mode.strip().lower()
        in SEMANTIC_SEGMENTATION_TRAINING_MODES
    )


def inject_model_precision_field(
    config: dict[str, Any],
    model_precision: str | None = None,
) -> dict[str, Any]:
    model_config = config.get("model")
    if not isinstance(model_config, dict) or "model_precision" in model_config:
        return config

    next_config = deep_copy_data(config)
    next_model: dict[str, Any] = {}
    inserted = False
    for key, value in next_config["model"].items():
        next_model[key] = value
        if key == "input_shape":
            next_model["model_precision"] = model_precision or ""
            inserted = True
    if not inserted:
        next_model["model_precision"] = model_precision or ""
    next_config["model"] = next_model
    return next_config


def use_case_has_framework_selector(use_case: str | None) -> bool:
    if not use_case:
        return False
    return len(discover_frameworks_for_use_case(use_case)) > 1


def get_use_case_dir(use_case: str) -> Path:
    return ROOT_DIR / use_case


def get_config_examples_dir(use_case: str) -> Path:
    return get_use_case_dir(use_case) / "config_file_examples"


def has_yaml_files(directory: Path, recursive: bool = False) -> bool:
    if not directory.exists() or not directory.is_dir():
        return False
    iterator = (
        directory.rglob("*.yaml")
        if recursive
        else directory.glob("*.yaml")
    )
    return any(iterator)


def is_ignored_use_case_name(value: Any) -> bool:
    return str(value or "").strip().lower() in IGNORED_USE_CASE_NAMES


def discover_supported_use_cases_from_filesystem() -> list[str]:
    use_cases: list[str] = []
    for path in sorted(ROOT_DIR.iterdir()):
        if not path.is_dir() or is_ignored_use_case_name(path.name):
            continue
        config_dirs = [
            path / "config_file_examples",
            path / "config_file_examples_pt",
        ]
        if any(
            has_yaml_files(config_dir, recursive=True)
            for config_dir in config_dirs
        ):
            use_cases.append(path.name)
    return use_cases


def discover_supported_use_cases() -> list[str]:
    db_use_cases = [
        use_case
        for use_case in require_catalog_db().list_use_case_names()
        if not is_ignored_use_case_name(use_case)
    ]
    filesystem_use_cases = discover_supported_use_cases_from_filesystem()
    return sorted(dict.fromkeys([*db_use_cases, *filesystem_use_cases]))


SUPPORTED_USE_CASES = discover_supported_use_cases()


def get_supported_use_cases() -> list[str]:
    global SUPPORTED_USE_CASES
    if not SUPPORTED_USE_CASES:
        SUPPORTED_USE_CASES = discover_supported_use_cases()
    return SUPPORTED_USE_CASES


@lru_cache(maxsize=None)
def discover_frameworks_for_use_case(use_case: str) -> list[str]:
    forced_frameworks = FRAMEWORKS_BY_USE_CASE.get(use_case)
    if forced_frameworks:
        return list(forced_frameworks)

    db_frameworks = require_catalog_db().list_frameworks_for_use_case(
        use_case
    )
    frameworks = (
        normalize_catalog_frameworks(db_frameworks) if db_frameworks else []
    )
    if frameworks:
        return frameworks

    use_case_dir = get_use_case_dir(use_case)

    pytorch_config_dir = use_case_dir / "config_file_examples_pt"
    if has_yaml_files(pytorch_config_dir, recursive=True):
        frameworks.append("pytorch")

    config_examples_dir = get_config_examples_dir(use_case)
    if has_yaml_files(config_examples_dir):
        frameworks.append("tensorflow")

    for directory_name in FRAMEWORK_DIR_NAMES["pytorch"]:
        framework_dir = config_examples_dir / directory_name
        if has_yaml_files(framework_dir, recursive=True):
            frameworks.append("pytorch")

    if not frameworks:
        return ["tensorflow"]
    normalized_frameworks = normalize_catalog_frameworks(frameworks)
    return normalized_frameworks


def get_template_search_dirs(use_case: str, framework: str) -> list[Path]:
    use_case_dir = get_use_case_dir(use_case)
    config_examples_dir = get_config_examples_dir(use_case)
    normalized_framework = normalize_catalog_framework(framework)
    search_dirs: list[Path] = []

    if normalized_framework == "pytorch":
        search_dirs.append(use_case_dir / "config_file_examples_pt")
        for directory_name in FRAMEWORK_DIR_NAMES["pytorch"]:
            search_dirs.append(config_examples_dir / directory_name)
        search_dirs = [
            path
            for path in search_dirs
            if path.exists() and path.is_dir()
        ]
        if search_dirs:
            return search_dirs

        if discover_frameworks_for_use_case(use_case) == ["pytorch"]:
            search_dirs.append(config_examples_dir)
    else:
        search_dirs.append(config_examples_dir)

    return [path for path in search_dirs if path.exists() and path.is_dir()]


def resolve_default_operation_mode(
    use_case: str,
    framework: str,
    available_modes: list[str],
) -> str | None:
    del use_case, framework

    if not available_modes:
        return None

    return available_modes[0]


@lru_cache(maxsize=None)
def discover_operation_templates_for_framework(
    use_case: str,
    framework: str,
) -> dict[str, Path]:
    templates: dict[str, list[Path]] = {}
    search_dirs = get_template_search_dirs(use_case, framework)
    dir_priority = {
        directory: index for index, directory in enumerate(search_dirs)
    }

    for config_dir in search_dirs:
        for template_path in sorted(config_dir.rglob("*.yaml")):
            content = load_cached_yaml_file(str(template_path))
            operation_mode = content.get("operation_mode")
            if isinstance(operation_mode, str) and operation_mode.strip():
                templates.setdefault(operation_mode.strip(), []).append(
                    template_path
                )

    selected: dict[str, Path] = {}
    for operation_mode, paths in templates.items():
        preferred_template_name = get_preferred_template_filename(
            operation_mode,
            use_case,
        )
        ranked_paths: list[
            tuple[bool, int, bool, int, str, str, Path]
        ] = []
        for path in paths:
            is_not_preferred_name = path.name != preferred_template_name
            is_not_n6_deployment = (
                operation_mode == "deployment"
                and not path.name.startswith("deployment_n6")
            )
            ranked_paths.append(
                (
                    is_not_n6_deployment,
                    dir_priority.get(path.parent, len(search_dirs)),
                    is_not_preferred_name,
                    len(path.parts),
                    path.name,
                    str(path),
                    path,
                )
            )
        selected[operation_mode] = sorted(ranked_paths)[0][-1]

    return selected


@lru_cache(maxsize=64)
def get_deployment_hardware_profiles(
    use_case: str,
    framework: str,
) -> tuple[tuple[str, str, str], ...]:
    profiles: list[tuple[str, str, str]] = []
    seen_profiles: set[tuple[str, str, str]] = set()

    for config_dir in get_template_search_dirs(use_case, framework):
        for template_path in sorted(config_dir.rglob("*.yaml")):
            config = load_cached_yaml_file(str(template_path))
            if str(config.get("operation_mode", "")).strip().lower() != "deployment":
                continue

            deployment_config = config.get("deployment")
            hardware_setup = (
                deployment_config.get("hardware_setup")
                if isinstance(deployment_config, dict)
                else None
            )
            if not isinstance(hardware_setup, dict):
                continue

            series = str(hardware_setup.get("serie", "")).strip()
            board = str(hardware_setup.get("board", "")).strip()
            c_project_path = str(
                deployment_config.get("c_project_path", "")
            ).strip()
            if not series or not board:
                continue

            profile = (series, board, c_project_path)
            if profile not in seen_profiles:
                seen_profiles.add(profile)
                profiles.append(profile)

    return tuple(profiles)


def normalize_deployment_hardware_selection(
    config: dict[str, Any],
    use_case: str,
    framework: str,
) -> dict[str, Any]:
    profiles = get_deployment_hardware_profiles(use_case, framework)
    if not profiles:
        return config

    deployment_config = config.get("deployment")
    if not isinstance(deployment_config, dict):
        deployment_config = {}
        config["deployment"] = deployment_config
    hardware_setup = deployment_config.get("hardware_setup")
    if not isinstance(hardware_setup, dict):
        hardware_setup = {}
        deployment_config["hardware_setup"] = hardware_setup

    supported_series = list(dict.fromkeys(profile[0] for profile in profiles))
    selected_series = str(hardware_setup.get("serie", "")).strip()
    if selected_series not in supported_series:
        selected_series = supported_series[0]
        hardware_setup["serie"] = selected_series

    series_profiles = [
        profile for profile in profiles if profile[0] == selected_series
    ]
    supported_boards = list(dict.fromkeys(profile[1] for profile in series_profiles))
    selected_board = str(hardware_setup.get("board", "")).strip()
    if selected_board not in supported_boards:
        selected_board = supported_boards[0]
        hardware_setup["board"] = selected_board

    board_profiles = [
        profile
        for profile in series_profiles
        if profile[1] == selected_board and profile[2]
    ]
    if board_profiles:
        current_project_path = str(
            deployment_config.get("c_project_path", "")
        ).strip()
        supported_project_paths = list(
            dict.fromkeys(profile[2] for profile in board_profiles)
        )
        if current_project_path not in supported_project_paths:
            deployment_config["c_project_path"] = supported_project_paths[0]

    return config


def get_preferred_template_filename(
    operation_mode: str,
    use_case: str | None = None,
) -> str:
    if use_case == "face_detection":
        if operation_mode == "prediction":
            return "prediction_yunet_config.yaml"
        if operation_mode == "deployment":
            return "deployment_n6_yunet_config.yaml"
    if operation_mode == "deployment":
        return "deployment_n6_config.yaml"
    return f"{operation_mode}_config.yaml"


@lru_cache(maxsize=None)
def find_model_type_operation_template(
    use_case: str,
    framework: str,
    operation_mode: str,
    model_type: str,
) -> Path | None:
    normalized_model_type = str(model_type or "").strip().lower()
    if not normalized_model_type:
        return None

    matching_paths: list[Path] = []
    for config_dir in get_template_search_dirs(use_case, framework):
        for template_path in sorted(config_dir.rglob("*.yaml")):
            content = load_cached_yaml_file(str(template_path))
            if str(content.get("operation_mode") or "").strip() != operation_mode:
                continue
            candidate_model_type = get_config_string_value(
                content,
                ("model", "model_type"),
            ).lower()
            if candidate_model_type == normalized_model_type:
                matching_paths.append(template_path)

    if not matching_paths:
        return None

    preferred_template_name = get_preferred_template_filename(
        operation_mode,
        use_case,
    )
    return sorted(
        matching_paths,
        key=lambda path: (
            operation_mode == "deployment"
            and not path.name.startswith("deployment_n6"),
            path.name != preferred_template_name,
            len(path.parts),
            path.name,
            str(path),
        ),
    )[0]


@lru_cache(maxsize=None)
def load_operation_mode_yaml_comments(
    use_case: str,
    framework: str,
    operation_mode: str,
) -> dict[str, str]:
    comments: dict[str, str] = {}
    for config_dir in get_template_search_dirs(use_case, framework):
        for template_path in sorted(config_dir.rglob("*.yaml")):
            content = load_cached_yaml_file(str(template_path))
            if str(content.get("operation_mode") or "").strip() != operation_mode:
                continue
            for field_path, comment in load_cached_yaml_comments(
                str(template_path)
            ).items():
                comments.setdefault(field_path, comment)
    return comments


def infer_use_case_from_config(
    config: dict[str, Any],
    fallback_use_case: str | None = None,
) -> str | None:
    if not isinstance(config, dict):
        return fallback_use_case

    supported_use_cases = get_supported_use_cases()
    if not supported_use_cases:
        return fallback_use_case

    operation_mode = str(config.get("operation_mode") or "").strip()
    model_name = get_config_string_value(config, ("model", "model_name"))
    dataset_name = get_config_string_value(
        config,
        ("dataset", "dataset_name"),
    )
    config_keys = {str(key) for key in config.keys()}
    scored_use_cases: list[tuple[int, str]] = []

    for candidate_use_case in supported_use_cases:
        score = 0
        model_dataset_pair_matched = False
        for preset in load_model_presets_for_use_case(candidate_use_case):
            preset_model_name = str(preset.get("model_name") or "").strip()
            preset_dataset_name = str(
                preset.get("dataset_name") or ""
            ).strip()

            model_matched = bool(
                model_name and preset_model_name == model_name
            )
            dataset_matched = bool(
                dataset_name
                and preset_dataset_name.lower() == dataset_name.lower()
            )

            if model_matched:
                score += 30
            if dataset_matched:
                score += 15
            if model_matched and dataset_matched:
                model_dataset_pair_matched = True
                break

        if model_dataset_pair_matched:
            score += 30

        for candidate_framework in discover_frameworks_for_use_case(
            candidate_use_case
        ):
            templates = discover_operation_templates_for_framework(
                candidate_use_case,
                candidate_framework,
            )
            if operation_mode and operation_mode in templates:
                score += 20
                template_config = load_cached_yaml_file(
                    str(templates[operation_mode])
                )
                if isinstance(template_config, dict):
                    template_keys = {
                        str(key) for key in template_config.keys()
                    }
                    score += len(config_keys & template_keys) * 3
                    score -= len(config_keys - template_keys)
            elif operation_mode:
                available_modes = get_available_operation_modes(
                    candidate_use_case,
                    candidate_framework,
                )
                if operation_mode in available_modes:
                    score += 8

        if score > 0:
            scored_use_cases.append((score, candidate_use_case))

    if not scored_use_cases:
        return fallback_use_case

    scored_use_cases.sort(key=lambda item: (-item[0], item[1]))
    return scored_use_cases[0][1]


@lru_cache(maxsize=None)
def get_available_operation_modes(use_case: str, framework: str) -> list[str]:
    filesystem_modes = list(
        discover_operation_templates_for_framework(use_case, framework).keys()
    )
    if use_case == "arc_fault_detection":
        parser_modes = discover_parser_operation_modes(use_case, framework)
        return order_operation_modes(parser_modes or filesystem_modes)

    db_modes = require_catalog_db().list_operation_modes_for_use_case(
        use_case,
        framework,
    )
    return order_operation_modes([*db_modes, *filesystem_modes])


def prepare_template(
    use_case: str,
    framework: str,
    operation_mode: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata = {
        "framework_note": "",
        "base_template": "",
        "mode_template": "",
        "template_sections": [],
        "template_comments": {},
    }
    config: dict[str, Any] = {}

    template_path = discover_operation_templates_for_framework(
        use_case,
        framework,
    ).get(operation_mode)
    if template_path:
        config = deep_copy_data(load_cached_yaml_file(str(template_path)))
        metadata["framework_note"] = ""
        metadata["base_template"] = ""
        metadata["mode_template"] = str(template_path)
        metadata["template_sections"] = list(config.keys())
        metadata["template_comments"] = load_cached_yaml_comments(
            str(template_path)
        )
    else:
        template_data = require_catalog_db().get_template_yaml(
            use_case,
            framework,
            operation_mode,
        )
        if isinstance(template_data, dict) and template_data:
            config = deep_copy_data(template_data)
            metadata["base_template"] = "catalog_db"
            metadata["mode_template"] = "catalog_db"
            metadata["template_sections"] = list(config.keys())

    if (
        use_case == "image_classification"
        and normalize_catalog_framework(framework) == "tensorflow"
        and operation_mode.strip().lower() == "chain_tqe"
    ):
        chain_tqeb_template_path = (
            discover_operation_templates_for_framework(
                use_case,
                framework,
            ).get("chain_tqeb")
        )
        if chain_tqeb_template_path is not None:
            chain_tqeb_config = load_cached_yaml_file(
                str(chain_tqeb_template_path)
            )
            chain_tqeb_dataset = chain_tqeb_config.get("dataset")
            if isinstance(chain_tqeb_dataset, dict):
                chain_tqe_dataset = config.get("dataset")
                config["dataset"] = merge_missing_checkpoint_fields(
                    chain_tqe_dataset
                    if isinstance(chain_tqe_dataset, dict)
                    else {},
                    chain_tqeb_dataset,
                )
                metadata["template_sections"] = list(config.keys())
                metadata["template_comments"] = {
                    **load_cached_yaml_comments(
                        str(chain_tqeb_template_path)
                    ),
                    **metadata["template_comments"],
                }
        chain_tqe_dataset = config.get("dataset")
        chain_tqeb_checkpoint_config = get_checkpoint_form_config_for_context(
            use_case,
            framework,
            "chain_tqeb",
            {"dataset": chain_tqe_dataset}
            if isinstance(chain_tqe_dataset, dict)
            else None,
        )
        chain_tqeb_checkpoint_dataset = chain_tqeb_checkpoint_config.get(
            "dataset"
        )
        if not isinstance(chain_tqeb_checkpoint_dataset, dict):
            chain_tqeb_checkpoint_config = get_checkpoint_form_config_for_context(
                use_case,
                framework,
                "chain_tqeb",
            )
            chain_tqeb_checkpoint_dataset = chain_tqeb_checkpoint_config.get(
                "dataset"
            )
        if isinstance(chain_tqeb_checkpoint_dataset, dict):
            chain_tqe_dataset = config.get("dataset")
            config["dataset"] = merge_missing_checkpoint_fields(
                chain_tqe_dataset
                if isinstance(chain_tqe_dataset, dict)
                else {},
                chain_tqeb_checkpoint_dataset,
            )

    if use_case == "time_series_classification":
        dataset_config = {
            "dataset_name": "custom_home_devices",
            "training_path": "./datasets/custom_home_devices/train.npz",
            "validation_path": "",
            "test_path": "./datasets/custom_home_devices/test.npz",
            "quantization_path": "",
            "prediction_path": "",
            "validation_split": 0.2,
            "test_split": 0.2,
            "dataset_path": "./datasets",
            "class_names": [
                "Kettle",
                "Toaster",
                "Washing Machine",
                "Tumbler",
                "Dishwasher",
                "Fridge/Freezer",
            ],
            "classes_file_path": "",
            "target": "label",
        }
        existing_dataset = config.get("dataset")
        if isinstance(existing_dataset, dict):
            dataset_config.update(existing_dataset)
        dataset_config["dataset_name"] = "custom_home_devices"
        config["dataset"] = dataset_config
        metadata["template_sections"] = list(config.keys())
    elif use_case == "hand_posture":
        dataset_config = {
            "dataset_name": "st_vl53l8cx",
            "dataset_subsetname": "8classes",
        }
        existing_dataset = config.get("dataset")
        if isinstance(existing_dataset, dict):
            dataset_config.update(existing_dataset)
        dataset_config.setdefault("dataset_name", "st_vl53l8cx")
        dataset_config.setdefault("dataset_subsetname", "8classes")
        config["dataset"] = dataset_config
        metadata["template_sections"] = list(config.keys())

    config["operation_mode"] = operation_mode

    quantization_config = config.get("quantization")
    if (
        isinstance(quantization_config, dict)
        and str(quantization_config.get("quantizer", "")).lower()
        == "onnx_quantizer"
    ):
        quantization_config["target_opset"] = 21
        onnx_quant_parameters = quantization_config.get(
            "onnx_quant_parameters"
        )
        if isinstance(onnx_quant_parameters, dict):
            onnx_quant_parameters["ChannelZeroingThreshold"] = 1e-7

    model_config = config.get("model")
    if isinstance(model_config, dict):
        model_config.setdefault("model_name", "")
        model_config.setdefault("model_path", "")

    if framework == "pytorch" and use_case_has_framework_selector(use_case):
        config.setdefault("model", {})
        if isinstance(config["model"], dict):
            config["model"]["framework"] = "torch"

    return config, metadata


@lru_cache(maxsize=None)
def discover_data_augmentation_catalog(
    use_case: str,
    framework: str,
) -> dict[str, Any]:
    return require_catalog_db().get_data_augmentation_catalog(
        use_case,
        framework,
    )


def get_active_augmentation_names(config: dict[str, Any] | None) -> list[str]:
    if not isinstance(config, dict):
        return []

    augmentation_config = config.get("data_augmentation")
    if not isinstance(augmentation_config, dict):
        return []

    return list(augmentation_config.keys())


def inject_data_augmentation_placeholder(
    config: dict[str, Any],
    augmentation_catalog: dict[str, Any] | None,
    allow_data_augmentation: bool,
) -> dict[str, Any]:
    if (
        not allow_data_augmentation
        or not augmentation_catalog
        or "data_augmentation" in config
    ):
        return config

    injected_config: dict[str, Any] = {}
    placeholder_inserted = False

    for key, value in config.items():
        if not placeholder_inserted and key in MODE_SECTION_KEYS:
            injected_config["data_augmentation"] = {}
            placeholder_inserted = True
        injected_config[key] = value

    if not placeholder_inserted:
        injected_config["data_augmentation"] = {}

    return injected_config


def build_react_augmentation_options(
    use_case: str,
    framework: str,
    config: dict[str, Any] | None,
) -> list[dict[str, str]]:
    augmentation_catalog = discover_data_augmentation_catalog(
        use_case,
        framework,
    )
    active_names = set(get_active_augmentation_names(config))

    return [
        {
            "label": name.replace("_", " ").title(),
            "value": name,
        }
        for name in augmentation_catalog
        if name not in active_names
    ]


def mutate_react_augmentation_config(
    config: dict[str, Any],
    use_case: str,
    framework: str,
    action: str | None,
    technique: str | None,
    selected_technique: str | None,
) -> tuple[dict[str, Any] | None, str | None]:
    if not action:
        return None, "No data augmentation action was provided."

    next_config = deep_copy_data(config)
    augmentation_config = next_config.get("data_augmentation")
    if augmentation_config is None:
        augmentation_config = {}
        next_config["data_augmentation"] = augmentation_config

    if not isinstance(augmentation_config, dict):
        return None, "The data_augmentation section is not editable."

    augmentation_catalog = discover_data_augmentation_catalog(
        use_case,
        framework,
    )

    if action == "add":
        target_technique = str(selected_technique or "").strip()
        if not target_technique:
            return None, "Select a data augmentation technique to add."
        if target_technique in augmentation_config:
            return next_config, None

        technique_defaults = augmentation_catalog.get(target_technique)
        if technique_defaults is None:
            return None, (
                "The selected data augmentation technique is not available "
                "for this use case."
            )

        augmentation_config[target_technique] = deep_copy_data(
            technique_defaults
        )
        return next_config, None

    target_technique = str(technique or "").strip()
    if not target_technique:
        return None, "Select a data augmentation technique first."

    if action == "remove":
        augmentation_config.pop(target_technique, None)
        return next_config, None

    if action in {"move_up", "move_down"}:
        if target_technique not in augmentation_config:
            return next_config, None

        ordered_names = list(augmentation_config.keys())
        current_index = ordered_names.index(target_technique)
        if action == "move_up":
            if current_index == 0:
                return next_config, None
            swap_index = current_index - 1
        else:
            if current_index == len(ordered_names) - 1:
                return next_config, None
            swap_index = current_index + 1

        ordered_names[current_index], ordered_names[swap_index] = (
            ordered_names[swap_index],
            ordered_names[current_index],
        )
        next_config["data_augmentation"] = reorder_mapping_by_keys(
            augmentation_config,
            ordered_names,
        )
        return next_config, None

    return None, "Unsupported data augmentation action."


def build_augmentation_manager(
    config: dict[str, Any] | None,
    augmentation_catalog: dict[str, Any] | None,
) -> html.Div:
    augmentation_catalog = augmentation_catalog or {}
    active_names = get_active_augmentation_names(config)
    available_names = [
        name for name in augmentation_catalog if name not in active_names
    ]

    if not augmentation_catalog:
        return html.Div(
            "No predefined data augmentation techniques were found for "
            "this use case.",
            style=NOTICE_STYLE,
        )

    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Label(
                                "Available techniques",
                                style=LABEL_STYLE,
                            ),
                            dcc.Dropdown(
                                id={
                                    "type": "augmentation-technique-dropdown",
                                    "scope": "global",
                                },
                                options=[
                                    {
                                        "label": name.replace(
                                            "_",
                                            " ",
                                        ).title(),
                                        "value": name,
                                    }
                                    for name in available_names
                                ],
                                placeholder="Select a technique to add",
                                disabled=not available_names,
                            ),
                        ],
                        style={"flex": "1", "minWidth": "280px"},
                    ),
                    html.Button(
                        "Add technique",
                        id={
                            "type": "add-augmentation-button",
                            "scope": "global",
                        },
                        n_clicks=0,
                        style=BUTTON_STYLE,
                        disabled=not available_names,
                    ),
                ],
                style={
                    "display": "flex",
                    "gap": "12px",
                    "flexWrap": "wrap",
                    "alignItems": "flex-end",
                },
            ),
            html.Div(
                "No augmentation technique is currently active. Add one "
                "from the list above.",
                style={
                    **NOTICE_STYLE,
                    "display": "none" if active_names else "block",
                },
            ),
        ]
    )


def render_scalar_field(
    path_parts: tuple[str, ...],
    value: Any,
    operation_mode_options: list[str] | None = None,
    framework_options: list[str] | None = None,
    field_specs: dict[str, Any] | None = None,
    dynamic_field_options: dict[str, list[dict[str, str]]] | None = None,
    field_help_overrides: dict[str, str] | None = None,
) -> html.Div:
    field_key = ".".join(path_parts)
    field_kind = detect_kind(value)
    field_spec = get_field_spec(field_specs, field_key)
    field_id = {
        "type": "config-field",
        "path": field_key,
        "kind": field_kind,
    }
    spec_control = str(field_spec.get("control", "")).lower()
    spec_options = normalize_field_options(field_spec.get("options"))
    field_options = None
    if isinstance(dynamic_field_options, dict):
        field_options = dynamic_field_options.get(field_key)
    is_select_field = field_options is not None or spec_control == "select"
    dataset_custom_mode = False
    preset_field_paths: set[str] = set()
    if isinstance(dynamic_field_options, dict):
        dataset_custom_mode = bool(
            dynamic_field_options.get(
                "dataset.dataset_name.__custom_mode",
                False,
            )
        )
        raw_preset_field_paths = dynamic_field_options.get(
            "__preset_field_paths",
            [],
        )
        if isinstance(raw_preset_field_paths, list):
            preset_field_paths = {
                str(path)
                for path in raw_preset_field_paths
                if str(path).strip()
            }
    is_preset_field = field_key in preset_field_paths

    if field_key == "framework" and framework_options:
        component = dcc.Dropdown(
            id=field_id,
            options=[
                {
                    "label": FRAMEWORK_LABELS.get(name, name.title()),
                    "value": name,
                }
                for name in framework_options
            ],
            value=value,
            clearable=False,
            className="app-select",
        )
    elif field_key == "operation_mode" and operation_mode_options:
        component = dcc.Dropdown(
            id=field_id,
            options=[
                {"label": mode.replace("_", " ").title(), "value": mode}
                for mode in operation_mode_options
            ],
            value=value,
            clearable=False,
            className="app-select",
        )
    elif field_key == "model.input_shape":
        suggestion_options = (
            field_options if field_options is not None else spec_options
        )
        suggestion_value = normalize_select_field_value(field_key, value)
        if not has_select_option(
            suggestion_options,
            suggestion_value,
        ):
            suggestion_value = None

        component = dcc.Dropdown(
            id={
                "type": "input-shape-suggestion",
                "path": field_key,
            },
            options=suggestion_options,
            value=suggestion_value,
            clearable=True,
            placeholder="Select a suggested shape",
            className="app-select",
        )
    elif field_key == "dataset.dataset_name":
        component = html.Div(
            [
                html.Div(
                    "Custom dataset mode enabled",
                    className="field-mode-badge field-mode-badge-custom",
                    style={
                        "display": (
                            "block" if dataset_custom_mode else "none"
                        ),
                    },
                ),
                dcc.Dropdown(
                    id=field_id,
                    options=(
                        field_options
                        if field_options is not None
                        else spec_options
                    ),
                    value=normalize_select_field_value(field_key, value),
                    clearable=bool(field_spec.get("clearable", False)),
                    placeholder="Select a suggested value",
                    className="app-select",
                ),
            ]
        )
    elif is_select_field:
        component = dcc.Dropdown(
            id=field_id,
            options=(
                field_options
                if field_options is not None
                else spec_options
            ),
            value=normalize_select_field_value(field_key, value),
            clearable=bool(field_spec.get("clearable", False)),
            placeholder=(
                "Type a model family or model name"
                if field_key == "model.model_name"
                else "Select a suggested value"
            ),
            className="app-select",
        )
    elif field_kind == "bool":
        component = dcc.Dropdown(
            id=field_id,
            options=[
                {"label": "True", "value": "true"},
                {"label": "False", "value": "false"},
            ],
            value="true" if value else "false",
            clearable=False,
            className="app-select",
        )
    elif should_render_unit_interval_control(value):
        slider_step = 1 if field_kind == "int" else 0.01
        component = html.Div(
            [
                dcc.Slider(
                    id=field_id,
                    min=0,
                    max=1,
                    step=slider_step,
                    value=value,
                    marks={
                        0: "0",
                        0.25: "0.25",
                        0.5: "0.5",
                        0.75: "0.75",
                        1: "1",
                    },
                    tooltip={
                        "placement": "bottom",
                        "always_visible": True,
                    },
                    className="unit-interval-slider",
                ),
                html.Div(
                    "Allowed range: 0 to 1",
                    className="unit-interval-hint",
                ),
            ],
            className="unit-interval-control",
        )
    elif field_kind in {"int", "float"}:
        component = dcc.Input(
            id=field_id,
            type="number",
            value=value,
            debounce=True,
            style=INPUT_STYLE,
        )
    elif field_kind == "list":
        component = dcc.Textarea(
            id=field_id,
            value=stringify_value(value),
            style={
                **INPUT_STYLE,
                "minHeight": "100px",
                "resize": "vertical",
            },
        )
    else:
        component = dcc.Textarea(
            id=field_id,
            value=stringify_value(value),
            style={
                **INPUT_STYLE,
                "minHeight": "48px",
                "resize": "vertical",
                "overflowX": "hidden",
                "whiteSpace": "pre-wrap",
            },
        )

    required_text = "Required" if field_spec.get("required") else None
    help_text = field_spec.get("help")
    if (
        isinstance(field_help_overrides, dict)
        and field_key in field_help_overrides
    ):
        help_text = field_help_overrides[field_key]

    extra_classes = ["yaml-field"]
    if is_preset_field:
        extra_classes.append("yaml-field-preset")
    if field_key == "dataset.dataset_name" and dataset_custom_mode:
        extra_classes.append("yaml-field-custom")

    return html.Div(
        [
            html.Label(
                field_spec.get("label", path_parts[-1]),
                style=LABEL_STYLE,
            ),
            component,
            html.Div(
                required_text,
                className="field-help field-required",
                style={
                    "fontSize": "12px",
                    "color": "#04572F",
                    "marginTop": "6px",
                    "display": "block" if required_text else "none",
                },
            ),
            html.Div(
                help_text,
                className="field-help",
                style={
                    "fontSize": "12px",
                    "color": "#525A63",
                    "marginTop": "6px",
                    "display": "block" if help_text else "none",
                },
            ),
            html.Div(
                field_key,
                className="field-path",
                style={
                    "fontSize": "12px",
                    "color": "#A6ADB5",
                    "marginTop": "4px",
                },
            ),
        ],
        className=" ".join(extra_classes),
        style=FIELD_STYLE,
    )


def render_config_form(
    config: dict[str, Any],
    parent_path: tuple[str, ...] = (),
    operation_mode_options: list[str] | None = None,
    framework_options: list[str] | None = None,
    augmentation_catalog: dict[str, Any] | None = None,
    field_specs: dict[str, Any] | None = None,
    dynamic_field_options: dict[str, list[dict[str, str]]] | None = None,
    field_help_overrides: dict[str, str] | None = None,
) -> list[Any]:
    children: list[Any] = []

    for key, value in config.items():
        current_path = parent_path + (key,)
        if should_hide_form_field(current_path):
            continue

        if isinstance(value, dict):
            nested_children = render_config_form(
                value,
                current_path,
                operation_mode_options,
                framework_options,
                augmentation_catalog,
                field_specs,
                dynamic_field_options,
                field_help_overrides,
            )

            if current_path == ("data_augmentation",):
                children.append(
                    html.Details(
                        [
                            html.Summary(
                                html.Span(
                                    key,
                                    className="yaml-section-title",
                                ),
                                className="yaml-section-summary",
                            ),
                            html.Div(
                                [
                                    build_augmentation_manager(
                                        config,
                                        augmentation_catalog,
                                    ),
                                    html.Div(
                                        nested_children,
                                        className=(
                                            "augmentation-sort-container"
                                        ),
                                        style={"marginTop": "14px"},
                                    ) if nested_children else html.Div(),
                                ],
                                className=(
                                    "yaml-section-body "
                                    "yaml-section-body-scroll"
                                ),
                                style={"marginTop": "14px"},
                            ),
                        ],
                        open=False,
                        className="yaml-section reveal",
                        style=SECTION_STYLE,
                        **{
                            "data-section-path": ".".join(current_path),
                            "data-section-depth": str(len(current_path)),
                        },
                    )
                )
                continue

            if parent_path == ("data_augmentation",):
                children.append(
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Span(
                                                className=(
                                                    "augmentation-drag-handle"
                                                ),
                                                **{"aria-hidden": "true"},
                                            ),
                                            html.Div(
                                                key.replace(
                                                    "_",
                                                    " ",
                                                ).title(),
                                                className="yaml-section-title",
                                                style={
                                                    "fontWeight": "600",
                                                    "color": "#03234B",
                                                },
                                            ),
                                        ],
                                        className=(
                                            "augmentation-technique-heading"
                                        ),
                                    ),
                                    html.Button(
                                        "Remove",
                                        id={
                                            "type": (
                                                "remove-augmentation-button"
                                            ),
                                            "technique": key,
                                        },
                                        n_clicks=0,
                                        style=REMOVE_AUGMENTATION_BUTTON_STYLE,
                                    ),
                                ],
                                style={
                                    **AUGMENTATION_TECHNIQUE_ROW_STYLE,
                                    "marginBottom": "12px",
                                },
                            ),
                            html.Div(
                                nested_children,
                                className="yaml-section-body",
                            ),
                        ],
                        className=(
                            "yaml-section augmentation-technique-card "
                            "reveal"
                        ),
                        draggable="true",
                        style=SECTION_STYLE,
                        **{
                            "data-augmentation-technique": key,
                            "data-section-depth": str(len(current_path)),
                        },
                    )
                )
                continue

            if not nested_children:
                continue

            children.append(
                html.Details(
                    [
                        html.Summary(
                            html.Span(
                                key,
                                className="yaml-section-title",
                            ),
                            className="yaml-section-summary",
                        ),
                        html.Div(
                            nested_children,
                            className="yaml-section-body",
                            style={"marginTop": "14px"},
                        ),
                    ],
                    open=False,
                    className="yaml-section reveal",
                    style=SECTION_STYLE,
                    **{
                        "data-section-path": ".".join(current_path),
                        "data-section-depth": str(len(current_path)),
                    },
                )
            )
        else:
            if parent_path == ("data_augmentation",):
                children.append(
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Span(
                                                className=(
                                                    "augmentation-drag-handle"
                                                ),
                                                **{"aria-hidden": "true"},
                                            ),
                                            html.Div(
                                                key.replace(
                                                    "_",
                                                    " ",
                                                ).title(),
                                                className="yaml-section-title",
                                                style={
                                                    "fontWeight": "600",
                                                    "color": "#03234B",
                                                },
                                            ),
                                        ],
                                        className=(
                                            "augmentation-technique-heading"
                                        ),
                                    ),
                                    html.Button(
                                        "Remove",
                                        id={
                                            "type": (
                                                "remove-augmentation-button"
                                            ),
                                            "technique": key,
                                        },
                                        n_clicks=0,
                                        style=REMOVE_AUGMENTATION_BUTTON_STYLE,
                                    ),
                                ],
                                style={
                                    **AUGMENTATION_TECHNIQUE_ROW_STYLE,
                                    "marginBottom": "12px",
                                },
                            ),
                            render_scalar_field(
                                current_path,
                                value,
                                operation_mode_options,
                                framework_options,
                                field_specs,
                                dynamic_field_options,
                                field_help_overrides,
                            ),
                        ],
                        className=(
                            "yaml-section augmentation-technique-card "
                            "reveal"
                        ),
                        draggable="true",
                        style=SECTION_STYLE,
                        **{
                            "data-augmentation-technique": key,
                            "data-section-depth": str(len(current_path)),
                        },
                    )
                )
                continue

            children.append(
                render_scalar_field(
                    current_path,
                    value,
                    operation_mode_options,
                    framework_options,
                    field_specs,
                    dynamic_field_options,
                    field_help_overrides,
                )
            )

    return children


def assign_nested_value(config: dict[str, Any], path: str, value: Any) -> None:
    current = config
    parts = path.split(".")
    for part in parts[:-1]:
        current = current.setdefault(part, {})
    current[parts[-1]] = value


def build_form_reconstruction_seed(
    base_config: dict[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(base_config, dict):
        return {}

    seed: dict[str, Any] = {}
    for key in ("operation_mode", "framework"):
        if key in base_config:
            seed[key] = deep_copy_data(base_config[key])
    return seed


def validate_quantization_float_value(
    field_path: str | None,
    value: float,
) -> None:
    if not math.isfinite(value):
        raise ValueError("Expected a finite float.")
    if (
        field_path
        == "quantization.iterative_quant_parameters.accuracy_tolerance"
        and not 0 <= value <= 100
    ):
        raise ValueError("Expected a float in the range [0, 100].")
    if (
        field_path
        == "quantization.iterative_quant_parameters.inspection_split"
        and not 0 < value <= 1.0
    ):
        raise ValueError("Expected a float in the range ]0, 1.0].")
    if (
        field_path
        == "quantization.onnx_quant_parameters.ChannelZeroingThreshold"
        and value <= 0
    ):
        raise ValueError("Expected a strictly positive float.")


def parse_field_value(
    kind: str,
    raw_value: Any,
    field_path: str | None = None,
) -> Any:
    preserved_value = preserve_quantization_scalar_style(
        raw_value,
        field_path,
    )
    if preserved_value is not None:
        return preserved_value

    is_blank = raw_value is None or (
        isinstance(raw_value, str) and not raw_value.strip()
    )
    allow_negative = field_path == "preprocessing.rescaling.offset"
    if kind == "bool":
        if isinstance(raw_value, bool):
            return raw_value
        return isinstance(raw_value, str) and raw_value.strip().lower() == "true"
    if kind == "int":
        # Counts/sizes (epochs, batch size, seed...) are never negative.
        if is_blank:
            return ""
        parsed_value = int(raw_value)
        return parsed_value if allow_negative else max(0, parsed_value)
    if kind == "float":
        if is_blank:
            return ""
        parsed_value = float(raw_value)
        validate_quantization_float_value(field_path, parsed_value)
        if field_path in {
            "feature_extraction.overlap",
            "preprocessing.overlap",
        } and not 0.0 <= parsed_value <= 0.5:
            raise ValueError("Expected a float between 0 and 0.5.")
        return parsed_value if allow_negative else max(0.0, parsed_value)
    if kind == "list":
        if raw_value in (None, ""):
            return []
        if isinstance(raw_value, list):
            return raw_value
        if isinstance(raw_value, tuple):
            return list(raw_value)
        styled_collection = preserve_quantization_collection_styles(
            raw_value,
            field_path,
        )
        if isinstance(styled_collection, list):
            return styled_collection
        parsed_sequence = parse_sequence_literal(raw_value)
        if isinstance(parsed_sequence, list):
            return parsed_sequence
        if isinstance(parsed_sequence, tuple):
            return list(parsed_sequence)
        parsed = yaml.safe_load(raw_value)
        if not isinstance(parsed, list):
            raise ValueError("Expected a YAML list.")
        return parsed
    if kind == "tuple":
        if is_blank:
            return ""
        if isinstance(raw_value, tuple):
            return raw_value
        if isinstance(raw_value, list):
            return tuple(raw_value)
        parsed_sequence = parse_sequence_literal(raw_value)
        if parsed_sequence is None:
            raise ValueError(
                "Expected a Python tuple like (224, 224, 3)."
            )
        return tuple(parsed_sequence)
    if kind == "string" and is_blank:
        return QuotedYamlString("")
    if kind == "null":
        return None if is_blank else str(raw_value)
    return "" if raw_value is None else str(raw_value)


def build_config_from_fields(
    values: list[Any],
    ids: list[dict[str, str]],
    base_config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    config = build_form_reconstruction_seed(base_config)
    errors: list[str] = []

    for raw_value, field_id in zip(values, ids):
        path = field_id["path"]
        kind = field_id["kind"]
        try:
            value = parse_field_value(kind, raw_value, path)
        except Exception as exc:  # pragma: no cover
            errors.append(f"{path}: {exc}")
            continue
        assign_nested_value(config, path, value)

    visible_top_level_keys = tuple(
        dict.fromkeys(
            field_id["path"].split(".", maxsplit=1)[0]
            for field_id in ids
            if isinstance(field_id, dict) and field_id.get("path")
        )
    )
    config = prune_config_to_allowed_top_level_keys(
        config,
        visible_top_level_keys,
    )
    visible_field_paths = tuple(
        dict.fromkeys(
            field_id["path"]
            for field_id in ids
            if isinstance(field_id, dict) and field_id.get("path")
        )
    )
    config = prune_config_to_visible_field_paths(config, visible_field_paths)

    return config, errors


def apply_framework_config(
    config: dict[str, Any],
    framework: str | None,
    use_case: str | None = None,
) -> dict[str, Any]:
    config.pop("framework", None)
    if framework == "pytorch" and use_case_has_framework_selector(use_case):
        config.setdefault("model", {})
        if isinstance(config["model"], dict):
            config["model"]["framework"] = "torch"
    elif isinstance(config.get("model"), dict):
        config["model"].pop("framework", None)
    return config


def build_selector_card() -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    html.Label("Use case", style=LABEL_STYLE),
                    dcc.Dropdown(
                        id="use-case-dropdown",
                        options=[
                            {
                                "label": value.replace("_", " ").title(),
                                "value": value,
                            }
                            for value in SUPPORTED_USE_CASES
                        ],
                        value=(
                            SUPPORTED_USE_CASES[0]
                            if SUPPORTED_USE_CASES
                            else None
                        ),
                        clearable=False,
                        className="app-select",
                    ),
                ],
                className="selector-field",
                style={"flex": "1", "minWidth": "260px"},
            ),
        ],
        className="selector-card reveal",
        style={
            **CARD_STYLE,
            "display": "flex",
            "gap": "16px",
            "flexWrap": "wrap",
        },
    )


def build_download_filename(
    use_case: str | None,
    framework: str | None,
    config: dict[str, Any],
    metadata: dict[str, Any] | None,
) -> str:
    metadata = metadata or {}

    if metadata.get("loaded_filename"):
        return f"{Path(metadata['loaded_filename']).stem}_edited.yaml"

    selected_operation_mode = config.get("operation_mode", "config")
    return (
        f"{(use_case or 'config').replace(' ', '_')}_"
        f"{(framework or 'tensorflow').replace(' ', '_')}_"
        f"{str(selected_operation_mode).replace(' ', '_')}.yaml"
    )


def normalize_dataset_class_metadata(
    config: dict[str, Any],
) -> dict[str, Any]:
    dataset_config = config.get("dataset")
    if not isinstance(dataset_config, dict):
        return config

    dataset_name = str(
        dataset_config.get("dataset_name", "")
    ).strip().lower()
    if dataset_name == "tf_flowers":
        dataset_config.pop("classes_file_path", None)
    return config


def normalize_model_source(config: dict[str, Any]) -> dict[str, Any]:
    model_config = config.get("model")
    if not isinstance(model_config, dict):
        return config

    model_precision = model_config.get("model_precision")
    if model_precision is None or (
        isinstance(model_precision, str) and not model_precision.strip()
    ):
        model_config.pop("model_precision", None)

    model_path = str(model_config.get("model_path") or "").strip()
    model_name = str(model_config.get("model_name") or "").strip()
    if model_path:
        model_config.pop("model_name", None)
    elif model_name:
        model_config.pop("model_path", None)
    return config


def normalize_model_name_for_model_type(
    config: dict[str, Any],
    use_case: str,
    framework: str,
) -> dict[str, Any]:
    if use_case != "object_detection":
        return config
    model_config = config.get("model")
    if not isinstance(model_config, dict) or model_config.get("model_path"):
        return config

    model_type = get_config_string_value(
        config,
        ("model", "model_type"),
    )
    if not model_type:
        return config
    compatible_presets = filter_model_presets_by_model_type(
        get_model_presets_for_framework(use_case, framework),
        model_type,
    )
    compatible_model_names = sorted(
        {
            str(preset.get("model_name") or "").strip()
            for preset in compatible_presets
            if str(preset.get("model_name") or "").strip()
        }
    )
    current_model_name = str(model_config.get("model_name") or "").strip()
    if (
        compatible_model_names
        and current_model_name not in compatible_model_names
    ):
        model_config["model_name"] = compatible_model_names[0]
    return config


def sanitize_config_for_operation_template(
    config: dict[str, Any],
    use_case: str | None,
    framework: str | None,
    preserve_dataset_fields: bool = False,
) -> dict[str, Any]:
    if not isinstance(config, dict):
        return config
    if not use_case or not framework:
        return normalize_model_source(config)

    operation_mode = get_config_string_value(config, ("operation_mode",))
    if not operation_mode:
        return normalize_model_source(config)

    config = deep_copy_data(config)
    config = normalize_pose_training_model_selection(
        config,
        use_case,
        operation_mode,
    )
    config = normalize_custom_model_input_shape(config, use_case)
    if not (
        use_case == "object_detection"
        and normalize_catalog_framework(framework) == "tensorflow"
    ):
        config = normalize_model_name_for_model_type(
            config,
            use_case,
            framework,
        )

    template_config, _ = prepare_template(
        use_case,
        framework,
        operation_mode,
    )
    model_type_template = find_model_type_operation_template(
        use_case,
        framework,
        operation_mode,
        get_config_string_value(config, ("model", "model_type")),
    )
    if model_type_template is not None:
        template_config = deep_copy_data(
            load_cached_yaml_file(str(model_type_template))
        )
    if use_case == "time_series_regression":
        template_config = apply_time_series_regression_dataset_schema(
            template_config,
            operation_mode,
            config,
        )
    if not template_config:
        return normalize_model_source(config)

    config_with_template_defaults = fill_missing_nested_values(
        config,
        template_config,
    )
    config_with_template_defaults = coerce_nested_values_like_template(
        config_with_template_defaults,
        template_config,
    )
    sanitized_config = prune_config_to_template(
        config_with_template_defaults,
        template_config,
        preserve_dataset_fields=preserve_dataset_fields,
    )
    model_precision = get_config_string_value(
        config,
        ("model", "model_precision"),
    )
    if model_precision:
        sanitized_model = sanitized_config.setdefault("model", {})
        if isinstance(sanitized_model, dict):
            sanitized_model["model_precision"] = model_precision
    if should_inject_model_pretrained_field(
        use_case,
        framework,
        operation_mode,
    ):
        source_model = config.get("model")
        pretrained = (
            source_model.get("pretrained", False)
            if isinstance(source_model, dict)
            else False
        )
        if isinstance(pretrained, str):
            pretrained = pretrained.strip().lower() == "true"
        if (
            get_config_string_value(config, ("model", "model_name"))
            != SEMANTIC_SEGMENTATION_PRETRAINED_MODEL_NAME
        ):
            pretrained = False
        sanitized_model = sanitized_config.setdefault("model", {})
        if isinstance(sanitized_model, dict):
            sanitized_model["pretrained"] = bool(pretrained)
    pretrained_dataset_name = get_config_string_value(
        config,
        ("model", "pretrained_dataset_name"),
    )
    if pretrained_dataset_name and should_inject_pretrained_dataset_field(
        use_case,
        operation_mode,
    ):
        sanitized_model = sanitized_config.setdefault("model", {})
        if isinstance(sanitized_model, dict):
            sanitized_model["pretrained_dataset_name"] = (
                pretrained_dataset_name
            )
    dataset_name = get_config_string_value(
        config,
        ("dataset", "dataset_name"),
    )
    _, subset_is_optional = get_dataset_subset_rule(
        use_case,
        framework,
        dataset_name,
    )
    selected_subset_name = get_config_string_value(
        config,
        ("dataset", "dataset_subsetname"),
    )
    sanitized_dataset = sanitized_config.get("dataset")
    if (
        get_dataset_filter_rule(use_case, framework)
        and subset_is_optional
        and not selected_subset_name
        and isinstance(sanitized_dataset, dict)
    ):
        sanitized_dataset["dataset_subsetname"] = ""
    dataset_format = get_config_string_value(
        config,
        ("dataset", "format"),
    )
    explicit_validation_split = get_config_string_value(
        config,
        ("dataset", "val_split"),
    )
    if (
        dataset_format.lower() == "voc"
        and explicit_validation_split
        and isinstance(sanitized_dataset, dict)
    ):
        sanitized_dataset.pop("validation_split", None)
    quantization_config = config.get("quantization")
    if (
        use_case in QUANTIZATION_QUANTIZERS_BY_USE_CASE
        and isinstance(quantization_config, dict)
    ):
        sanitized_config["quantization"] = deep_copy_data(
            quantization_config
        )
    sanitized_config = inject_quantization_operating_mode_field(
        sanitized_config,
        use_case,
        framework,
        get_config_string_value(
            config,
            ("quantization", "operating_mode"),
        ),
    )
    template_dataset = template_config.get("dataset")
    output_dataset = sanitized_config.get("dataset")
    if not preserve_dataset_fields and isinstance(
        template_dataset,
        dict,
    ) and isinstance(
        output_dataset,
        dict,
    ):
        for key in list(output_dataset.keys()):
            if (
                key not in template_dataset
                and key not in DATASET_CLASS_METADATA_KEYS
            ):
                output_dataset.pop(key, None)
    sanitized_config = normalize_dataset_class_metadata(sanitized_config)
    sanitized_config = normalize_model_source(sanitized_config)
    return normalize_custom_model_input_shape(sanitized_config, use_case)


def place_operation_mode_after_general(
    config: dict[str, Any],
) -> dict[str, Any]:
    if "general" not in config or "operation_mode" not in config:
        return config

    return {
        "general": config["general"],
        "operation_mode": config["operation_mode"],
        **{
            key: value
            for key, value in config.items()
            if key not in {"general", "operation_mode"}
        },
    }


def resolve_current_config(
    values: list[Any],
    ids: list[dict[str, str]],
    framework: str | None,
    config_store: dict[str, Any] | None,
    use_case: str | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    if ids:
        config, errors = build_config_from_fields(
            values,
            ids,
            config_store,
        )
        if errors:
            return None, errors
    elif isinstance(config_store, dict):
        config = config_store
    else:
        return None, []

    config = apply_framework_config(config, framework, use_case)
    config = sanitize_config_for_operation_template(
        config,
        use_case,
        framework,
    )
    config = normalize_model_source(config)
    return config, []


def resolve_use_case_entry_script(use_case: str | None) -> Path | None:
    if not use_case:
        return None

    candidate = ROOT_DIR / use_case / "stm32ai_main.py"
    if candidate.exists():
        return candidate
    return None


def get_experiment_run_dir(run_id: str) -> Path:
    return RUNS_ROOT_DIR / run_id


def build_experiment_run_id(use_case: str | None) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (use_case or "run").lower()).strip("-")
    if not slug:
        slug = "run"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{slug}-{timestamp}-{uuid4().hex[:8]}"


def normalize_terminal_log_text(content: str) -> str:
    content = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", content)
    if "\r" not in content and "\b" not in content:
        normalized_content = content
    else:
        lines: list[str] = []
        current_line: list[str] = []
        index = 0
        while index < len(content):
            char = content[index]
            if char == "\r":
                if index + 1 < len(content) and content[index + 1] == "\n":
                    lines.append("".join(current_line))
                    current_line = []
                    index += 2
                    continue
                current_line = []
            elif char == "\n":
                lines.append("".join(current_line))
                current_line = []
            elif char == "\b":
                if current_line:
                    current_line.pop()
            else:
                current_line.append(char)
            index += 1

        if current_line:
            lines.append("".join(current_line))
        normalized_content = "\n".join(lines)

    return "\n".join(
        line
        for line in normalized_content.splitlines()
        if not re.fullmatch(r"\s*\d+/?\s*", line)
    )


def read_log_tail(log_path: Path, max_chars: int = 120_000) -> str:
    if not log_path.exists():
        return ""

    try:
        with log_path.open("rb") as log_file:
            log_file.seek(0, os.SEEK_END)
            file_size = log_file.tell()
            log_file.seek(max(0, file_size - max_chars * 2))
            content = log_file.read().decode("utf-8", errors="replace")
    except OSError:
        return ""

    content = normalize_terminal_log_text(content)

    if len(content) <= max_chars:
        return content

    return content[-max_chars:]


def read_text_preview(file_path: Path, max_chars: int = 120_000) -> str:
    if not file_path.exists():
        return ""

    try:
        content = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""

    if len(content) <= max_chars:
        return content

    return content[:max_chars]


def format_bytes(value: int | None) -> str:
    if not value or value < 0:
        return "Unknown"

    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(value)
    unit_index = 0
    while size >= 1024 and unit_index < len(units) - 1:
        size /= 1024
        unit_index += 1

    if unit_index == 0:
        return f"{int(size)} {units[unit_index]}"
    return f"{size:.1f} {units[unit_index]}"


def get_total_memory_bytes() -> int | None:
    if os.name == "nt":
        try:
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            memory_status = MemoryStatusEx(
                dwLength=ctypes.sizeof(MemoryStatusEx)
            )
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(
                ctypes.byref(memory_status)
            ):
                return int(memory_status.ullTotalPhys)
        except (AttributeError, OSError, ValueError):
            return None

    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        page_count = int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None

    if page_size <= 0 or page_count <= 0:
        return None

    return page_size * page_count


def get_gpu_descriptions() -> list[str]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return []

    try:
        result = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    if result.returncode != 0:
        return []

    return [
        line.strip()
        for line in result.stdout.splitlines()
        if line.strip()
    ]


def get_host_hardware_info() -> dict[str, Any]:
    uname = platform.uname()
    cpu_model = (
        uname.processor
        or platform.processor()
        or os.environ.get("PROCESSOR_IDENTIFIER")
        or uname.machine
        or "Unknown"
    )
    return {
        "hostname": socket.gethostname(),
        "os": f"{uname.system} {uname.release}".strip(),
        "python": platform.python_version(),
        "cpu": cpu_model,
        "cpu_cores": os.cpu_count() or 0,
        "ram": format_bytes(get_total_memory_bytes()),
        "gpus": get_gpu_descriptions(),
    }


def parse_numeric_metric(raw_value: str | None) -> float | None:
    if raw_value is None:
        return None

    stripped_value = str(raw_value).strip()
    if not stripped_value or stripped_value.upper() in {"N/A", "[N/A]"}:
        return None

    try:
        return float(stripped_value)
    except ValueError:
        return None


def get_live_gpu_metrics() -> list[dict[str, Any]]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return []

    try:
        result = subprocess.run(
            [
                nvidia_smi,
                (
                    "--query-gpu=name,utilization.gpu,memory.used,"
                    "memory.total,temperature.gpu"
                ),
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    if result.returncode != 0:
        return []

    gpu_metrics: list[dict[str, Any]] = []
    for index, line in enumerate(result.stdout.splitlines()):
        if not line.strip():
            continue

        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 5:
            continue

        name = parts[0] or f"GPU {index}"
        utilization = parse_numeric_metric(parts[1])
        memory_used = parse_numeric_metric(parts[2])
        memory_total = parse_numeric_metric(parts[3])
        temperature = parse_numeric_metric(parts[4])
        memory_percent = None
        if memory_used is not None and memory_total not in (None, 0):
            memory_percent = round((memory_used / memory_total) * 100, 1)

        gpu_metrics.append(
            {
                "label": f"GPU {index}",
                "name": name,
                "util_percent": utilization,
                "memory_used_mb": memory_used,
                "memory_total_mb": memory_total,
                "memory_percent": memory_percent,
                "temperature_c": temperature,
            }
        )

    return gpu_metrics


def get_live_hardware_snapshot(
    hardware_info: dict[str, Any] | None,
) -> dict[str, Any]:
    hardware_info = hardware_info or {}
    ram_percent = None
    ram_used_bytes = None
    ram_total_bytes = None
    cpu_percent = None

    if psutil is not None:
        cpu_percent = round(float(psutil.cpu_percent(interval=0.1)), 1)
        virtual_memory = psutil.virtual_memory()
        ram_percent = round(float(virtual_memory.percent), 1)
        ram_used_bytes = int(virtual_memory.used)
        ram_total_bytes = int(virtual_memory.total)

    return {
        "hostname": hardware_info.get("hostname") or socket.gethostname(),
        "os": hardware_info.get("os") or platform.platform(),
        "python": hardware_info.get("python") or platform.python_version(),
        "cpu": hardware_info.get("cpu") or "Unknown",
        "cpu_cores": hardware_info.get("cpu_cores") or os.cpu_count() or 0,
        "ram_total": hardware_info.get("ram") or format_bytes(ram_total_bytes),
        "cpu_percent": cpu_percent,
        "ram_percent": ram_percent,
        "ram_used": format_bytes(ram_used_bytes),
        "ram_total_live": format_bytes(ram_total_bytes),
        "gpus": get_live_gpu_metrics(),
        "gpu_descriptions": hardware_info.get("gpus") or [],
        "sample_time": datetime.now().strftime("%H:%M:%S"),
    }


def append_hardware_history(
    run_id: str,
    live_snapshot: dict[str, Any],
) -> dict[str, Any]:
    history = HARDWARE_METRIC_HISTORY.setdefault(
        run_id,
        {
            "timestamps": [],
            "cpu": [],
            "ram": [],
            "gpu_util": {},
            "gpu_mem": {},
        },
    )

    history["timestamps"].append(live_snapshot.get("sample_time", ""))
    history["cpu"].append(live_snapshot.get("cpu_percent"))
    history["ram"].append(live_snapshot.get("ram_percent"))

    gpu_util_history = history["gpu_util"]
    gpu_mem_history = history["gpu_mem"]
    current_gpu_labels: list[str] = []
    for gpu in live_snapshot.get("gpus", []):
        label = str(gpu.get("label") or gpu.get("name") or "GPU")
        current_gpu_labels.append(label)
        gpu_util_history.setdefault(label, []).append(gpu.get("util_percent"))
        gpu_mem_history.setdefault(label, []).append(gpu.get("memory_percent"))

    history_length = len(history["timestamps"])
    for label, values in list(gpu_util_history.items()):
        if label not in current_gpu_labels:
            values.append(None)
    for label, values in list(gpu_mem_history.items()):
        if label not in current_gpu_labels:
            values.append(None)

    for key in ("timestamps", "cpu", "ram"):
        history[key] = history[key][-HARDWARE_HISTORY_LIMIT:]

    for key in ("gpu_util", "gpu_mem"):
        trimmed: dict[str, list[Any]] = {}
        for label, values in history[key].items():
            normalized_values = list(values)
            if len(normalized_values) < history_length:
                missing_count = history_length - len(normalized_values)
                normalized_values = (
                    [None] * missing_count
                ) + normalized_values
            trimmed[label] = normalized_values[-HARDWARE_HISTORY_LIMIT:]
        history[key] = trimmed

    return history


def build_monitor_tile(
    label: str,
    value_text: str,
    subtext: str,
    percent: float | None,
    accent_color: str,
) -> html.Div:
    clamped_percent = 0 if percent is None else max(0, min(percent, 100))
    return html.Div(
        [
            html.Div(
                label,
                style={
                    "fontSize": "12px",
                    "textTransform": "uppercase",
                    "letterSpacing": "0.08em",
                    "color": "#8EA0B5",
                },
            ),
            html.Div(
                value_text,
                style={
                    "fontSize": "16px",
                    "fontWeight": "800",
                    "color": "#001B3D",
                    "marginTop": "6px",
                    "lineHeight": "1.1",
                },
            ),
            html.Div(
                subtext,
                style={
                    "fontSize": "11px",
                    "color": "#475467",
                    "marginTop": "4px",
                    "minHeight": "18px",
                    "lineHeight": "1.25",
                },
            ),
            html.Div(
                [
                    html.Div(
                        style={
                            "height": "100%",
                            "width": f"{clamped_percent:.1f}%",
                            "borderRadius": "999px",
                            "background": accent_color,
                            "boxShadow": f"0 0 18px {accent_color}",
                        }
                    )
                ],
                style={
                    "height": "8px",
                    "marginTop": "14px",
                    "borderRadius": "999px",
                    "background": "rgba(148, 163, 184, 0.18)",
                    "overflow": "hidden",
                },
            ),
        ],
        style={
            "padding": "18px",
            "borderRadius": "18px",
            "background": "#FFFFFF",
            "border": f"1px solid {accent_color}",
            "boxShadow": "0 12px 26px rgba(3, 35, 75, 0.08)",
        },
    )


def build_monitor_figure(
    title: str,
    timestamps: list[str],
    series: list[dict[str, Any]],
) -> dict[str, Any]:
    tick_count = min(max(len(timestamps) // 4, 3), 6) if timestamps else 0
    return {
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": str(item.get("name", "Series")),
                "x": timestamps,
                "y": item.get("values", []),
                "line": {
                    "color": item.get("color", "#3CB4E6"),
                    "width": 2.5,
                    "shape": "spline",
                    "smoothing": 0.5,
                },
                "hovertemplate": "%{y:.1f}%<extra>%{fullData.name}</extra>",
                "connectgaps": False,
            }
            for item in series
        ],
        "layout": {
            "title": {
                "text": title,
                "font": {"color": "#03234B", "size": 15},
                "x": 0.03,
                "y": 0.97,
                "yanchor": "top",
            },
            "margin": {"l": 52, "r": 20, "t": 72, "b": 46},
            "paper_bgcolor": "#FFFFFF",
            "plot_bgcolor": "#F8FAFC",
            "font": {"color": "#03234B"},
            "hovermode": "x unified",
            "legend": {
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.12,
                "xanchor": "left",
                "x": 0,
                "font": {"size": 11, "color": "#525A63"},
                "itemwidth": 70,
            },
            "xaxis": {
                "showgrid": False,
                "showline": True,
                "linecolor": "rgba(166, 173, 181, 0.6)",
                "linewidth": 1,
                "mirror": False,
                "tickfont": {"size": 10, "color": "#667085"},
                "tickangle": 0,
                "tickmode": "auto",
                "nticks": tick_count,
                "ticks": "outside",
                "ticklen": 5,
                "tickcolor": "rgba(166, 173, 181, 0.8)",
                "automargin": True,
                "ticklabelposition": "outside",
                "color": "#667085",
            },
            "yaxis": {
                "range": [0, 100],
                "ticksuffix": "%",
                "tickmode": "array",
                "tickvals": [0, 25, 50, 75, 100],
                "showline": False,
                "showgrid": True,
                "gridwidth": 1,
                "gridcolor": "rgba(166, 173, 181, 0.18)",
                "zeroline": False,
                "tickfont": {"size": 10, "color": "#667085"},
                "ticks": "outside",
                "ticklen": 4,
                "tickcolor": "rgba(166, 173, 181, 0.8)",
                "automargin": True,
                "ticklabelposition": "outside",
                "color": "#667085",
            },
        },
    }


def build_terminal_monitor(live_snapshot: dict[str, Any]) -> html.Pre:
    cpu_percent_text = (
        f"{live_snapshot.get('cpu_percent')}%"
        if live_snapshot.get("cpu_percent") is not None
        else "N/A%"
    )
    ram_percent_text = (
        f"{live_snapshot.get('ram_percent')}%"
        if live_snapshot.get("ram_percent") is not None
        else "N/A%"
    )
    lines = [
        (
            "SAMPLE   "
            f"{live_snapshot.get('sample_time', '--:--:--')} | "
            f"CPU {cpu_percent_text} | "
            f"RAM {ram_percent_text}"
        ),
    ]

    gpu_metrics = live_snapshot.get("gpus") or []
    if gpu_metrics:
        for gpu in gpu_metrics:
            gpu_util_text = (
                f"{gpu.get('util_percent')}%"
                if gpu.get("util_percent") is not None
                else "N/A%"
            )
            gpu_mem_text = (
                f"{gpu.get('memory_percent')}%"
                if gpu.get("memory_percent") is not None
                else "N/A%"
            )
            gpu_temp_text = (
                f"{gpu.get('temperature_c')}C"
                if gpu.get("temperature_c") is not None
                else "N/AC"
            )
            lines.append(
                (
                    f"{gpu.get('label', 'GPU'):8} "
                    f"{gpu.get('name', 'Unknown')} | "
                    f"UTIL {gpu_util_text} | "
                    f"MEM {gpu_mem_text} | "
                    f"TEMP {gpu_temp_text}"
                )
            )
    else:
        lines.append("GPU      No live NVIDIA GPU metrics detected")

    return html.Pre(
        "\n".join(lines),
        style={
            **RUN_BOX_STYLE,
            "height": "auto",
            "minHeight": "140px",
            "background": "#F8FAFC",
            "color": "#03234B",
            "border": "1px solid rgba(166, 173, 181, 0.5)",
            "boxShadow": "0 10px 24px rgba(3, 35, 75, 0.06)",
        },
    )


def write_run_metadata(run_id: str, metadata: dict[str, Any]) -> None:
    run_dir = get_experiment_run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = run_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_run_metadata(run_id: str) -> dict[str, Any] | None:
    metadata_path = get_experiment_run_dir(run_id) / "metadata.json"
    if not metadata_path.exists():
        return None

    try:
        loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    return loaded if isinstance(loaded, dict) else None


def compute_yaml_sha256(yaml_text: str) -> str:
    return hashlib.sha256(yaml_text.encode("utf-8")).hexdigest()


def is_process_running(pid: Any) -> bool:
    try:
        process_id = int(pid)
    except (TypeError, ValueError):
        return False

    if process_id <= 0:
        return False

    if psutil is not None:
        try:
            return psutil.pid_exists(process_id)
        except (OSError, ValueError):
            return False

    try:
        os.kill(process_id, 0)
    except OSError:
        return False
    return True


def is_run_process_running(metadata: dict[str, Any]) -> bool:
    process_id = metadata.get("pid")
    if not is_process_running(process_id):
        return False
    if psutil is None:
        return True

    try:
        command_line = psutil.Process(int(process_id)).cmdline()
    except (OSError, ValueError, psutil.Error):
        return False

    expected_script = Path(str(metadata.get("script_path") or "")).name
    expected_run_dir = str(
        Path(str(metadata.get("yaml_path") or "")).parent.resolve()
    ).lower()
    has_expected_script = bool(expected_script) and any(
        Path(argument).name == expected_script for argument in command_line
    )
    has_expected_run_dir = bool(expected_run_dir) and any(
        str(argument).lower() == expected_run_dir for argument in command_line
    )
    return has_expected_script and has_expected_run_dir


def infer_run_finished_at(metadata: dict[str, Any]) -> str:
    log_path = Path(str(metadata.get("log_path") or ""))
    try:
        modified_at = datetime.fromtimestamp(
            log_path.stat().st_mtime,
            tz=timezone.utc,
        )
    except OSError:
        modified_at = datetime.now(timezone.utc)
    return modified_at.isoformat()


def recover_stored_run_state(
    run_id: str,
    stored_metadata: dict[str, Any],
) -> dict[str, Any]:
    recovered_metadata = deep_copy_data(stored_metadata)
    stored_status = str(recovered_metadata.get("status") or "").lower()

    if stored_status == "running":
        recovered_metadata["status"] = (
            "running"
            if is_run_process_running(recovered_metadata)
            else "interrupted"
        )
        if recovered_metadata["status"] == "interrupted":
            recovered_metadata["exit_code"] = None
            recovered_metadata["finished_at"] = infer_run_finished_at(
                recovered_metadata
            )
            write_run_metadata(run_id, recovered_metadata)
    elif (
        stored_status in {"success", "failed", "interrupted"}
        and not recovered_metadata.get("finished_at")
    ):
        recovered_metadata["finished_at"] = infer_run_finished_at(
            recovered_metadata
        )
        write_run_metadata(run_id, recovered_metadata)

    return recovered_metadata


def list_stored_runs(limit: int = 40) -> list[dict[str, Any]]:
    if not RUNS_ROOT_DIR.exists():
        return []

    run_summaries: list[dict[str, Any]] = []
    for run_dir in RUNS_ROOT_DIR.iterdir():
        if not run_dir.is_dir():
            continue

        metadata = load_run_metadata(run_dir.name)
        if metadata is None:
            continue

        recovered_metadata = recover_stored_run_state(run_dir.name, metadata)
        run_summaries.append(
            {
                "run_id": run_dir.name,
                "use_case": recovered_metadata.get("use_case"),
                "status": recovered_metadata.get("status"),
                "exit_code": recovered_metadata.get("exit_code"),
                "created_at": recovered_metadata.get("created_at"),
                "url": f"/st-edge-ai-model-configurator/runs/{run_dir.name}",
            }
        )

    return sorted(
        run_summaries,
        key=lambda item: str(item.get("created_at") or ""),
        reverse=True,
    )[:limit]


def find_matching_running_run(
    use_case: str,
    yaml_text: str,
) -> dict[str, Any] | None:
    yaml_sha256 = compute_yaml_sha256(yaml_text)

    for run_id, run_state in sorted(EXPERIMENT_RUNS.items(), reverse=True):
        if run_state.get("use_case") != use_case:
            continue

        process = run_state.get("process")
        exit_code = process.poll() if process else run_state.get("exit_code")
        if exit_code is not None:
            continue

        if run_state.get("yaml_sha256") == yaml_sha256:
            return {**run_state, "run_id": run_id, "status": "running"}

    if not RUNS_ROOT_DIR.exists():
        return None

    for run_dir in sorted(
        (path for path in RUNS_ROOT_DIR.iterdir() if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    ):
        metadata = load_run_metadata(run_dir.name)
        if metadata is None:
            continue
        if metadata.get("use_case") != use_case:
            continue
        if metadata.get("yaml_sha256") != yaml_sha256:
            continue

        recovered_metadata = recover_stored_run_state(run_dir.name, metadata)
        if recovered_metadata.get("status") == "running":
            return {
                **recovered_metadata,
                "run_id": run_dir.name,
            }

    return None


def find_running_runs_for_use_case(
    use_case: str,
) -> list[tuple[str, dict[str, Any]]]:
    running_runs: dict[str, dict[str, Any]] = {}

    for run_id, run_state in EXPERIMENT_RUNS.items():
        if run_state.get("use_case") != use_case:
            continue
        process = run_state.get("process")
        if process is not None and process.poll() is None:
            running_runs[run_id] = run_state

    if RUNS_ROOT_DIR.exists():
        for run_dir in RUNS_ROOT_DIR.iterdir():
            if not run_dir.is_dir() or run_dir.name in running_runs:
                continue
            metadata = load_run_metadata(run_dir.name)
            if metadata is None or metadata.get("use_case") != use_case:
                continue
            recovered_metadata = recover_stored_run_state(run_dir.name, metadata)
            if recovered_metadata.get("status") == "running":
                running_runs[run_dir.name] = recovered_metadata

    return list(running_runs.items())


def stop_experiment_run(
    run_id: str,
    run_state: dict[str, Any],
    stop_reason: str = (
        "Stopped because a different YAML configuration was launched."
    ),
) -> None:
    process_id = int(run_state.get("pid") or 0)
    process = run_state.get("process")

    if process_id <= 0 or not is_process_running(process_id):
        return

    if psutil is not None:
        try:
            root_process = psutil.Process(process_id)
            expected_script = Path(str(run_state.get("script_path") or "")).name
            command_line = root_process.cmdline()
            if expected_script and not any(
                Path(argument).name == expected_script
                for argument in command_line
            ):
                raise RuntimeError(
                    f"Run {run_id} PID no longer matches its training script."
                )

            child_processes = root_process.children(recursive=True)
            if process is not None and process.poll() is None:
                process.terminate()
            else:
                root_process.terminate()
            for child_process in child_processes:
                child_process.terminate()

            if process is not None:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                _, still_running = psutil.wait_procs(
                    child_processes,
                    timeout=10,
                )
            else:
                process_tree = [*child_processes, root_process]
                _, still_running = psutil.wait_procs(process_tree, timeout=10)
            for child_process in still_running:
                child_process.kill()
            if still_running:
                psutil.wait_procs(still_running, timeout=5)
        except psutil.NoSuchProcess:
            return
        except psutil.Error as exc:
            raise RuntimeError(
                f"Unable to stop the previous experiment run {run_id}."
            ) from exc
    elif process is not None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    else:
        os.kill(process_id, signal.SIGTERM)

    exit_code = process.poll() if process is not None else None
    run_state["status"] = "interrupted"
    run_state["exit_code"] = (
        exit_code if exit_code is not None else -signal.SIGTERM
    )
    run_state["finished_at"] = datetime.now(timezone.utc).isoformat()
    run_state["stop_reason"] = stop_reason
    write_run_metadata(
        run_id,
        {key: value for key, value in run_state.items() if key != "process"},
    )


def stop_running_runs_for_use_case(use_case: str) -> None:
    for run_id, run_state in find_running_runs_for_use_case(use_case):
        stop_experiment_run(run_id, run_state)


def classify_run_artifact(path: Path) -> str:
    normalized_name = path.stem.lower().replace("-", "_").replace(" ", "_")
    if "confusion" in normalized_name and "matrix" in normalized_name:
        return "confusion-matrix"

    suffix = path.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}:
        return "image"
    if suffix in {".html", ".htm", ".pdf", ".md"}:
        return "report"
    if suffix in {".onnx", ".tflite", ".h5", ".keras", ".pth", ".pt"}:
        return "model"
    if suffix in {".csv", ".json", ".yaml", ".yml", ".txt", ".log"}:
        return "data"
    return "file"


def classify_model_artifact(path: Path) -> str:
    normalized_parts = [part.lower().replace("-", "_") for part in path.parts]
    if path.suffix.lower() == ".tflite" or any(
        "quantiz" in part for part in normalized_parts
    ):
        return "quantized-model"
    return "trained-model"


def is_intermediate_model_artifact(path: Path) -> bool:
    normalized_parts = [part.lower().replace("-", "_") for part in path.parts]
    normalized_stem = path.stem.lower().replace("-", "_")
    return (
        "auxiliary_models" in normalized_parts
        or "weights" in normalized_stem
        or normalized_stem.startswith(
            (
                "base_model",
                "best_augmented_model",
                "last_",
                "optimized_model",
            )
        )
    )


def select_run_model_artifacts(
    artifacts: list[dict[str, Any]],
    completed_step_ids: set[str],
) -> list[dict[str, Any]]:
    non_model_artifacts = [
        item
        for item in artifacts
        if item.get("type") not in {"trained-model", "quantized-model"}
    ]
    trained_models = [
        item
        for item in artifacts
        if item.get("type") == "trained-model"
        and "training" in completed_step_ids
    ]
    quantized_models = [
        item
        for item in artifacts
        if item.get("type") == "quantized-model"
        and "quantization" in completed_step_ids
    ]

    selected_trained_models: list[dict[str, Any]] = []
    if trained_models:
        generic_names = {
            "best_model",
            "best_model_classification",
            "model_best",
        }

        def trained_model_rank(item: dict[str, Any]) -> tuple[int, float]:
            model_path = Path(str(item.get("path") or ""))
            normalized_stem = model_path.stem.lower().replace("-", "_")
            try:
                modified_at = model_path.stat().st_mtime
            except OSError:
                modified_at = 0
            return (normalized_stem not in generic_names, modified_at)

        selected_trained_models.append(max(trained_models, key=trained_model_rank))

    quantized_models.sort(key=lambda item: str(item.get("label") or ""))
    return [
        *non_model_artifacts,
        *selected_trained_models,
        *quantized_models,
    ]


def extract_operation_mode_from_yaml_text(yaml_text: Any) -> str:
    if not isinstance(yaml_text, str) or not yaml_text.strip():
        return ""

    try:
        loaded_yaml = yaml.safe_load(yaml_text)
    except yaml.YAMLError:
        loaded_yaml = None

    if isinstance(loaded_yaml, dict):
        operation_mode = loaded_yaml.get("operation_mode")
        if isinstance(operation_mode, str):
            return operation_mode.strip().lower()

    for line in yaml_text.splitlines():
        match = re.match(r"^\s*operation_mode\s*:\s*(.*?)\s*(?:#.*)?$", line)
        if match:
            return match.group(1).strip().strip("'\"").lower()

    return ""


def parse_yaml_mapping_from_text(yaml_text: Any) -> dict[str, Any]:
    if not isinstance(yaml_text, str) or not yaml_text.strip():
        return {}

    try:
        loaded_yaml = yaml.safe_load(yaml_text)
    except yaml.YAMLError:
        return {}

    return loaded_yaml if isinstance(loaded_yaml, dict) else {}


def parse_run_created_timestamp(run_payload: dict[str, Any]) -> float | None:
    created_at = run_payload.get("created_at")
    if not isinstance(created_at, str) or not created_at.strip():
        return None

    try:
        return datetime.fromisoformat(created_at).timestamp()
    except ValueError:
        return None


def get_recent_child_dirs(
    root: Path,
    created_timestamp: float | None,
    excluded_paths: set[Path] | None = None,
) -> list[Path]:
    if not root.exists() or not root.is_dir():
        return []

    # Only consider output directories created/updated at or after this run
    # started (with a small grace for clock skew). A wider window would pick up
    # folders that belong to previous runs and surface their artifacts here.
    # When the start time is unknown, fall back to the single most recent dated
    # folder, which is still the best guess for this run's output.
    threshold = (created_timestamp - 10) if created_timestamp is not None else 0
    children: list[Path] = []
    try:
        for child in root.iterdir():
            if not child.is_dir() or child.stat().st_mtime < threshold:
                continue
            try:
                resolved_child = child.resolve()
            except OSError:
                resolved_child = child
            if excluded_paths and resolved_child in excluded_paths:
                continue
            children.append(child)
    except OSError:
        return []

    children.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    # A single run writes to a single output directory, so keep only the most
    # recent match to avoid mixing in sibling runs' results.
    return children[:1]


def resolve_configured_output_path(
    value: Any,
    working_directory: Path,
) -> tuple[Path | None, bool]:
    if not isinstance(value, str) or not value.strip():
        return None, False

    raw_path = value.strip().strip("'\"")
    if "://" in raw_path:
        return None, False

    is_template_path = "${" in raw_path
    if is_template_path:
        raw_path = raw_path.split("${", 1)[0].rstrip("/\\")

    if not raw_path:
        return None, is_template_path

    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = working_directory / path

    return path, is_template_path


def extract_configured_output_roots(
    run_payload: dict[str, Any],
) -> list[Path]:
    working_directory = Path(str(run_payload.get("working_directory", "")))
    yaml_config = parse_yaml_mapping_from_text(run_payload.get("yaml_text"))
    if not yaml_config:
        return []

    configured_values: list[Any] = []
    output_keys = {
        "log_dir",
        "logs_dir",
        "output_dir",
        "output_path",
        "outputs_dir",
        "plots_dir",
        "prediction_output_dir",
        "prediction_outputs_dir",
        "prediction_result_dir",
        "prediction_results_dir",
        "result_dir",
        "results_dir",
        "save_dir",
    }

    def collect_output_values(value: Any) -> None:
        if isinstance(value, dict):
            for key, nested_value in value.items():
                if str(key) in output_keys:
                    configured_values.append(nested_value)
                collect_output_values(nested_value)
        elif isinstance(value, list):
            for nested_value in value:
                collect_output_values(nested_value)

    collect_output_values(yaml_config)

    hydra_config = yaml_config.get("hydra")
    if isinstance(hydra_config, dict):
        for section_name in ("run", "sweep"):
            section = hydra_config.get(section_name)
            if isinstance(section, dict):
                configured_values.append(section.get("dir"))

    created_timestamp = parse_run_created_timestamp(run_payload)
    excluded_paths = get_preexisting_output_dirs(run_payload)
    roots: list[Path] = []
    for value in configured_values:
        path, is_template_path = resolve_configured_output_path(
            value,
            working_directory,
        )
        if path is None:
            continue
        if is_template_path:
            # Only include the dated output directory created for THIS run.
            # Never fall back to the shared parent (e.g. experiments_outputs),
            # otherwise every historical run's artifacts would be listed here.
            roots.extend(
                get_recent_child_dirs(
                    path,
                    created_timestamp,
                    excluded_paths,
                )
            )
            continue
        roots.append(path)

    return roots


def extract_configured_mlflow_roots(
    run_payload: dict[str, Any],
) -> list[Path]:
    working_directory = Path(str(run_payload.get("working_directory", "")))
    yaml_config = parse_yaml_mapping_from_text(run_payload.get("yaml_text"))
    mlflow_config = yaml_config.get("mlflow")
    if not isinstance(mlflow_config, dict):
        return []

    path, _ = resolve_configured_output_path(
        mlflow_config.get("uri"),
        working_directory,
    )
    return [path] if path is not None else []


def is_prediction_output_artifact(
    path: Path,
    relative_path: str,
    source: str,
    operation_mode: str,
) -> bool:
    if "prediction" not in operation_mode:
        return False

    if path.name in {"metadata.json", "run.log"}:
        return False

    if path.suffix.lower() in {".yaml", ".yml"}:
        return False

    normalized_source = source.lower().replace("-", "_")
    normalized_path = f"{source}/{relative_path}/{path.name}".lower()
    normalized_path = normalized_path.replace("-", "_").replace(" ", "_")

    if normalized_source in {"output", "outputs", "prediction", "predictions"}:
        return True

    return any(
        token in normalized_path
        for token in (
            "bbox",
            "boxes",
            "detection",
            "inference",
            "label",
            "labels",
            "mask",
            "output",
            "prediction",
            "predictions",
            "predict",
            "result",
            "results",
            "score",
            "scores",
        )
    )


def extract_prediction_tables_from_log(log_text: str) -> list[dict[str, Any]]:
    lines = log_text.splitlines()
    tables: list[dict[str, Any]] = []
    current_rows: list[list[str]] = []

    for line in lines:
        stripped_line = line.strip()
        if not stripped_line.startswith("|"):
            if current_rows:
                table = build_prediction_table_from_rows(current_rows)
                if table:
                    tables.append(table)
                current_rows = []
            continue

        cells = [cell.strip() for cell in stripped_line.strip("|").split("|")]
        if any(cells):
            current_rows.append(cells)

    if current_rows:
        table = build_prediction_table_from_rows(current_rows)
        if table:
            tables.append(table)

    return tables[:4]


def build_prediction_table_from_rows(
    rows: list[list[str]],
) -> dict[str, Any] | None:
    header_index = next(
        (
            index
            for index, row in enumerate(rows)
            if any(cell.lower() == "prediction" for cell in row)
            and any(cell.lower() == "scores" for cell in row)
        ),
        None,
    )
    if header_index is None:
        return None

    header = rows[header_index]
    data_rows = rows[header_index + 1:]
    data_rows = [
        row
        for row in data_rows
        if len(row) == len(header) and any(cell for cell in row)
    ]
    if not data_rows:
        return None

    return {
        "columns": header,
        "label": "Prediction results",
        "rows": data_rows[:40],
        "source": "live run log",
    }


def is_training_metric_file(path: Path) -> bool:
    normalized_path = str(path).lower().replace("-", "_").replace(" ", "_")
    return any(
        token in normalized_path
        for token in (
            "history",
            "metric",
            "metrics",
            "training",
            "train_log",
            "tensorboard",
        )
    )


def coerce_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        normalized_value = value.strip().replace("%", "")
        if not normalized_value:
            return None
        try:
            return float(normalized_value)
        except ValueError:
            return None
    return None


def is_metric_column(name: str) -> bool:
    normalized_name = name.lower()
    return any(
        token in normalized_name
        for token in (
            "acc",
            "auc",
            "dice",
            "f1",
            "iou",
            "loss",
            "mae",
            "map",
            "mse",
            "precision",
            "recall",
            "top",
            "val_",
        )
    )


def build_metric_series_from_rows(
    rows: list[dict[str, Any]],
    source: str,
    max_points: int = 80,
) -> list[dict[str, Any]]:
    if not rows:
        return []

    x_keys = ("epoch", "step", "iteration", "iter", "batch")
    columns = sorted({str(key) for row in rows for key in row.keys()})
    x_key = next((key for key in columns if key.lower() in x_keys), None)
    series: list[dict[str, Any]] = []

    excluded_tokens = (
        "access",
        "epoch",
        "step",
        "iteration",
        "iter",
        "batch",
        "index",
        "idx",
        "timestamp",
        "date",
        "name",
        "path",
        "port",
        "serial",
        "file",
        "image",
        "sample",
        "unnamed",
    )

    for column in columns:
        if column == x_key:
            continue

        # Keep every metric in the whitelist, plus any other numeric column
        # that does not look like an axis/identifier. This lets non-standard
        # metrics (psnr, ssim, snr, lr, custom scores, ...) show up as curves.
        normalized_column = column.lower()
        if not is_metric_column(column) and any(
            token in normalized_column for token in excluded_tokens
        ):
            continue

        points: list[dict[str, float]] = []
        for index, row in enumerate(rows):
            y_value = coerce_float(row.get(column))
            if y_value is None:
                continue
            x_value = coerce_float(row.get(x_key)) if x_key else None
            points.append(
                {
                    "x": x_value if x_value is not None else index + 1,
                    "y": y_value,
                }
            )

        if len(points) < 2:
            continue

        if len(points) > max_points:
            step = max(1, len(points) // max_points)
            points = points[::step][:max_points]

        series.append({"label": column, "points": points, "source": source})

    return series


def extract_metric_rows_from_json(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]

    if not isinstance(value, dict):
        return []

    for key in ("history", "metrics", "logs"):
        nested_value = value.get(key)
        nested_rows = extract_metric_rows_from_json(nested_value)
        if nested_rows:
            return nested_rows

    numeric_lists = {
        key: item
        for key, item in value.items()
        if (
            isinstance(item, list)
            and item
            and coerce_float(item[0]) is not None
        )
    }
    if not numeric_lists:
        has_numeric_value = any(
            coerce_float(item) is not None for item in value.values()
        )
        return [value] if has_numeric_value else []

    max_length = max(len(item) for item in numeric_lists.values())
    return [
        {
            key: item[index]
            for key, item in numeric_lists.items()
            if index < len(item)
        }
        for index in range(max_length)
    ]


def extract_training_log_rows_from_text(
    log_text: str,
    max_lines: int = 800,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    metric_pattern = re.compile(
        r"([A-Za-z][\w./-]*):\s*(-?\d+(?:\.\d+)?(?:e[-+]?\d+)?)"
    )
    epoch_pattern = re.compile(r"epoch\s+(\d+)(?:\s*/\s*\d+)?", re.IGNORECASE)
    lines = log_text.splitlines()

    for line in lines[-max_lines:]:
        metric_matches = metric_pattern.findall(line)
        if not metric_matches:
            continue

        row: dict[str, Any] = {}
        for key, value in metric_matches:
            # Drop file/module references (e.g. "gpu_device.cc:2022") and any
            # token that is not an actual training metric. Without this, the
            # CUDA / TensorFlow banner lines pollute the curves with values
            # such as GPU, capability, device, ...
            if "." in key or not is_metric_column(key):
                continue
            row[key] = value

        if not row:
            continue

        epoch_match = epoch_pattern.search(line)
        if epoch_match:
            row["epoch"] = epoch_match.group(1)
        rows.append(row)

    return rows


def extract_training_log_rows(
    path: Path,
    max_lines: int = 800,
) -> list[dict[str, Any]]:
    try:
        log_text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    return extract_training_log_rows_from_text(log_text, max_lines=max_lines)


def build_live_run_metric_series(log_text: str) -> list[dict[str, Any]]:
    live_log_rows = extract_training_log_rows_from_text(log_text)
    return build_metric_series_from_rows(live_log_rows, "live run log")


def should_show_training_metric_series(
    use_case: Any,
    operation_mode: str | None,
) -> bool:
    if str(use_case or "").strip() != "speech_enhancement":
        return True

    normalized_mode = str(operation_mode or "").strip().lower()
    if normalized_mode == "training":
        return True
    return "training" in CHAIN_STEP_DEFINITIONS.get(normalized_mode, [])


CHAIN_STEP_DEFINITIONS: dict[str, list[str]] = {
    "chain_tqe": ["training", "evaluation_float", "quantization", "evaluation_quantized"],
    "chain_tqeb": [
        "training",
        "evaluation_float",
        "quantization",
        "evaluation_quantized",
        "benchmarking",
    ],
    "chain_eqe": ["evaluation_float", "quantization", "evaluation_quantized"],
    "chain_eqeb": [
        "evaluation_float",
        "quantization",
        "evaluation_quantized",
        "benchmarking",
    ],
    "chain_qb": ["quantization", "benchmarking"],
    "chain_qd": ["quantization", "deployment"],
    "chain_tb": ["training", "benchmarking"],
    "chain_tbqeb": [
        "training",
        "benchmarking",
        "quantization",
        "evaluation_quantized",
        "benchmarking_quantized",
    ],
}

STEP_LABELS: dict[str, str] = {
    "training": "Training",
    "evaluation_float": "Evaluation (float model)",
    "quantization": "Quantization",
    "evaluation_quantized": "Evaluation (quantized model)",
    "benchmarking": "Benchmarking",
    "benchmarking_quantized": "Benchmarking (quantized model)",
    "deployment": "Deployment",
}

# These marker phrases come from shared code (common/) or are duplicated
# near-identically across every use case's trainer/evaluator/quantizer, which
# is what makes them usable as generic step boundaries regardless of use case.
STEP_START_PATTERNS: dict[str, re.Pattern[str]] = {
    "training": re.compile(r"Starting training(?:\.\.\.)?", re.IGNORECASE),
    "evaluation_float": re.compile(
        r"Evaluating the float(?: [a-z0-9_-]+)* model",
        re.IGNORECASE,
    ),
    "quantization": re.compile(r"Quantizing", re.IGNORECASE),
    "evaluation_quantized": re.compile(
        r"Evaluating the quantized(?: [a-z0-9_-]+)* model",
        re.IGNORECASE,
    ),
    "benchmarking": re.compile(
        r"Starting the model benchmark on target", re.IGNORECASE
    ),
    "benchmarking_quantized": re.compile(
        r"Starting the model benchmark on target", re.IGNORECASE
    ),
    "deployment": re.compile(
        r"Generating.*header file for Getting Started", re.IGNORECASE
    ),
}

CHAIN_COMPLETE_PATTERN = re.compile(r"chain_\w+ complete", re.IGNORECASE)

STEP_SUMMARY_LABEL_TOKENS = (
    "acc",
    "auc",
    "dice",
    "f1",
    "iou",
    "loss",
    "mae",
    "map",
    "mse",
    "precision",
    "psnr",
    "rank",
    "recall",
    "runtime",
    "score",
    "ssim",
    "top",
)


def is_step_summary_label(label: str) -> bool:
    normalized_label = label.lower()
    return any(token in normalized_label for token in STEP_SUMMARY_LABEL_TOKENS)


# Matches result lines shared across use cases, e.g.:
#   "[INFO] : Accuracy of float model on validation_set = 76.16%"
#   "Rank-1 accuracy of float model : 82.3 %"
#   "Patch-level Accuracy of float model = 91.2%"
STEP_METRIC_LINE_PATTERN = re.compile(
    r"^(?:\[INFO\]\s*:?\s*)?([A-Za-z][\w \-/]*?)\s*[:=]\s*"
    r"(-?[\d.]+(?:e[-+]?\d+)?)\s*(%)?\s*\.?\s*$"
)
STEP_RUNTIME_PATTERN = re.compile(
    r"runtime:?\s*(\d+:\d{2}:\d{2}(?:\.\d+)?)", re.IGNORECASE
)
STEP_OUTPUT_MODEL_PATTERN = re.compile(
    r"full_model_(name|path)\s*:\s*(.+)$", re.IGNORECASE
)
STEP_BENCHMARK_METRIC_PATTERN = re.compile(
    r"^(?:\[INFO\]\s*:?\s*)?"
    r"(Total RAM|RAM Activations|RAM Runtime|Total Flash|Flash Weights|"
    r"Estimated Flash Code|MACCs|Internal RAM usage|External RAM usage|"
    r"Number of cycles|Inference Time)\s*:\s*"
    r"(-?[\d.]+(?:e[-+]?\d+)?)\s*(?:\(([^)]+)\))?\s*$",
    re.IGNORECASE,
)
STEP_COCO_METRIC_PATTERN = re.compile(
    r"Average\s+(Precision|Recall)\s+\((AP|AR)\)\s+@\[\s*"
    r"IoU=([^|]+)\|\s*area=\s*([^|]+)\|\s*maxDets=\s*(\d+)\s*\]"
    r"\s*=\s*(-?[\d.]+(?:e[-+]?\d+)?)",
    re.IGNORECASE,
)


def extract_coco_summary_metric(line: str) -> tuple[str, str] | None:
    match = STEP_COCO_METRIC_PATTERN.search(line)
    if match is None:
        return None

    _metric_name, abbreviation, raw_iou, raw_area, max_detections, value = (
        match.groups()
    )
    iou = re.sub(r"\s+", "", raw_iou)
    area = raw_area.strip().lower()
    if area != "all" or max_detections != "100":
        return None

    if abbreviation.upper() == "AP":
        labels = {
            "0.50:0.95": "COCO AP",
            "0.50": "COCO AP50",
            "0.75": "COCO AP75",
        }
        label = labels.get(iou)
    else:
        label = "COCO AR" if iou == "0.50:0.95" else None
    if label is None:
        return None
    try:
        formatted_value = f"{float(value):.3f}"
    except ValueError:
        formatted_value = value
    return label, formatted_value


def extract_step_summary(step_lines: list[str]) -> dict[str, str]:
    step_text = "\n".join(step_lines)
    summary: dict[str, str] = {}

    epoch_matches = re.findall(r"Epoch (\d+)/(\d+)", step_text)
    if epoch_matches:
        summary["Epochs completed"] = f"{epoch_matches[-1][0]} / {epoch_matches[-1][1]}"

    for raw_line in step_lines:
        stripped_line = raw_line.strip()
        if not stripped_line:
            continue

        runtime_match = STEP_RUNTIME_PATTERN.search(stripped_line)
        if runtime_match:
            summary.setdefault("Runtime", runtime_match.group(1))
            continue

        model_match = STEP_OUTPUT_MODEL_PATTERN.match(stripped_line)
        if model_match:
            label = (
                "Output model"
                if model_match.group(1).lower() == "name"
                else "Output model path"
            )
            summary[label] = model_match.group(2).strip()
            continue

        benchmark_metric_match = STEP_BENCHMARK_METRIC_PATTERN.match(
            stripped_line
        )
        if benchmark_metric_match:
            label, value, unit = benchmark_metric_match.groups()
            summary[label.strip()] = f"{value} {unit}" if unit else value
            continue

        coco_metric = extract_coco_summary_metric(stripped_line)
        if coco_metric:
            label, value = coco_metric
            summary[label] = value
            continue

        metric_match = STEP_METRIC_LINE_PATTERN.match(stripped_line)
        if metric_match:
            label, value, percent_sign = metric_match.groups()
            label = label.strip()
            if is_step_summary_label(label):
                try:
                    formatted_value = f"{float(value):.2f}"
                except ValueError:
                    formatted_value = value
                summary[label] = f"{formatted_value}%" if percent_sign else formatted_value

    return summary


def format_persisted_metric_value(value: Any) -> str:
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return str(value).strip()


def resolve_contextual_evaluation_step_id(
    step_ids: list[str],
    quantization_started: bool,
) -> str | None:
    preferred_step_id = (
        "evaluation_quantized" if quantization_started else "evaluation_float"
    )
    if preferred_step_id in step_ids:
        return preferred_step_id
    return "evaluation" if "evaluation" in step_ids else None


def extract_persisted_step_summaries(
    log_text: str,
    step_ids: list[str],
) -> dict[str, dict[str, str]]:
    summaries = {step_id: {} for step_id in step_ids}
    if not log_text.strip() or not step_ids:
        return summaries

    aliases = {
        "evaluation_float": ("evaluation_float", "evaluation"),
        "evaluation_quantized": ("evaluation_quantized", "evaluation"),
    }

    def resolve_step_id(preferred_step_id: str) -> str | None:
        for candidate in aliases.get(preferred_step_id, (preferred_step_id,)):
            if candidate in summaries:
                return candidate
        return step_ids[0] if len(step_ids) == 1 else None

    def add_summary(preferred_step_id: str, label: str, value: Any) -> None:
        step_id = resolve_step_id(preferred_step_id)
        normalized_value = str(value).strip()
        if step_id and label and normalized_value:
            summaries[step_id][label] = normalized_value

    lines = log_text.splitlines()
    normalized_log_text = log_text.lower()
    has_quantized_od_evaluation = (
        "quantized tflite object detection model dataset used"
        in normalized_log_text
    )
    quantization_started = False
    active_evaluation_step_id: str | None = None
    benchmark_step_ids = [
        step_id
        for step_id in step_ids
        if step_id in {"benchmarking", "benchmarking_quantized"}
    ]
    active_benchmark_step_id: str | None = None
    benchmark_start_count = 0
    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        normalized_line = line.lower()

        if re.search(r"\bquantiz(?:ing|ation)\b", normalized_line):
            quantization_started = True
        if "evaluating the float" in normalized_line and "model" in normalized_line:
            active_evaluation_step_id = "evaluation_float"
        elif "evaluating the quantized" in normalized_line and "model" in normalized_line:
            active_evaluation_step_id = "evaluation_quantized"
        if "starting the model benchmark on target" in normalized_line:
            if benchmark_step_ids:
                active_benchmark_step_id = benchmark_step_ids[
                    min(benchmark_start_count, len(benchmark_step_ids) - 1)
                ]
            benchmark_start_count += 1

        if normalized_line == "the last epoch history :":
            if index + 2 >= len(lines):
                continue
            try:
                metric_names = ast.literal_eval(lines[index + 1].strip())
                metric_values = ast.literal_eval(lines[index + 2].strip())
            except (SyntaxError, ValueError):
                continue
            if not isinstance(metric_names, list) or not isinstance(metric_values, list):
                continue
            for metric_name, metric_value in zip(metric_names, metric_values):
                label = str(metric_name).replace("_", " ").strip().title()
                add_summary(
                    "training",
                    label,
                    format_persisted_metric_value(metric_value),
                )
            continue

        text_match = re.match(
            r"^(Dataset|Weights from model file|Model name|Training runtime|"
            r"Average time per epoch)\s*:\s*(.+)$",
            line,
            re.IGNORECASE,
        )
        if text_match:
            label, value = text_match.groups()
            add_summary("training", label.strip().title(), value)
            continue

        parameter_match = re.match(
            r"^Nb params of (float|quantized) model\s*:\s*(\d+)\s*$",
            line,
            re.IGNORECASE,
        )
        if parameter_match:
            model_type, value = parameter_match.groups()
            preferred_step_id = (
                "evaluation_quantized"
                if model_type.lower() == "quantized"
                else "evaluation_float"
            )
            add_summary(preferred_step_id, "Model parameters", value)
            continue

        benchmark_metric_match = STEP_BENCHMARK_METRIC_PATTERN.match(line)
        if benchmark_metric_match:
            label, value, unit = benchmark_metric_match.groups()
            add_summary(
                active_benchmark_step_id or "benchmarking",
                label.strip(),
                f"{format_persisted_metric_value(value)} {unit}"
                if unit
                else format_persisted_metric_value(value),
            )
            continue

        coco_metric = extract_coco_summary_metric(line)
        if coco_metric:
            label, value = coco_metric
            evaluation_step_id = active_evaluation_step_id
            if evaluation_step_id is None:
                for following_line in lines[index + 1:]:
                    normalized_following_line = following_line.strip().lower()
                    if (
                        "quantized tflite object detection model dataset used"
                        in normalized_following_line
                    ):
                        evaluation_step_id = "evaluation_quantized"
                        break
                    if re.search(
                        r"(?:keras|onnx) object detection model dataset used",
                        normalized_following_line,
                    ):
                        evaluation_step_id = "evaluation_float"
                        break
            if evaluation_step_id is None and has_quantized_od_evaluation:
                evaluation_step_id = "evaluation_quantized"
            if evaluation_step_id is None:
                evaluation_step_id = resolve_contextual_evaluation_step_id(
                    step_ids,
                    quantization_started,
                )
            if evaluation_step_id:
                add_summary(evaluation_step_id, label, value)
            continue

        metric_match = STEP_METRIC_LINE_PATTERN.match(line)
        if metric_match:
            label, value, percent_sign = metric_match.groups()
            normalized_label = label.lower()
            if "quantized model" in normalized_label:
                preferred_step_id = "evaluation_quantized"
            elif "float model" in normalized_label:
                preferred_step_id = "evaluation_float"
            elif normalized_label.startswith("evaluation "):
                preferred_step_id = (
                    active_evaluation_step_id
                    or resolve_contextual_evaluation_step_id(
                        step_ids,
                        quantization_started,
                    )
                )
            elif "quant" in normalized_label or "snr" in normalized_label:
                preferred_step_id = "quantization"
            elif "benchmark" in normalized_label or "board" in normalized_label:
                preferred_step_id = "benchmarking"
            elif is_step_summary_label(label):
                preferred_step_id = "training"
            else:
                continue
            formatted_value = format_persisted_metric_value(value)
            add_summary(
                preferred_step_id,
                label.strip(),
                f"{formatted_value}%" if percent_sign else formatted_value,
            )
            continue

        benchmark_match = re.match(
            r"^(stedgeai core version|Benchmarking board)\s*:\s*(.+)$",
            line,
            re.IGNORECASE,
        )
        if benchmark_match:
            label, value = benchmark_match.groups()
            if (
                label.strip().lower() == "stedgeai core version"
                and value.strip().lower() in {"none", "null", "n/a"}
            ):
                continue
            add_summary("benchmarking", label.strip().title(), value)
            continue

        quantization_match = re.match(
            r"^(Quantization (?:granularity|parameters|extra options))\s*:\s*(.+)$",
            line,
            re.IGNORECASE,
        )
        if quantization_match:
            label, value = quantization_match.groups()
            add_summary("quantization", label.strip(), value)

    return summaries


def merge_persisted_step_summaries(
    steps: list[dict[str, Any]],
    persisted_log_text: str,
) -> list[dict[str, Any]]:
    step_ids = [str(step.get("id") or "") for step in steps]
    persisted_summaries = extract_persisted_step_summaries(
        persisted_log_text,
        step_ids,
    )
    normalized_log = persisted_log_text.lower()
    completed_step_ids: set[str] = set()
    if "the last epoch history" in normalized_log or "training runtime" in normalized_log:
        completed_step_ids.add("training")
    if re.search(r"(?:accuracy|loss).*float model", normalized_log):
        completed_step_ids.add("evaluation_float")
    if "quantization complete" in normalized_log or re.search(
        r"accuracy.*quantized model",
        normalized_log,
    ):
        completed_step_ids.add("quantization")
    if re.search(r"(?:accuracy|loss).*quantized model", normalized_log):
        completed_step_ids.add("evaluation_quantized")
    has_quantized_od_evaluation = (
        "quantized tflite object detection model dataset used" in normalized_log
    )
    has_float_od_evaluation = bool(
        re.search(
            r"(?:keras|onnx) object detection model dataset used",
            normalized_log,
        )
        or re.search(r"evaluating the float(?: [a-z0-9_-]+)* model", normalized_log)
    )
    if has_quantized_od_evaluation:
        completed_step_ids.add("evaluation_quantized")
    if has_float_od_evaluation:
        completed_step_ids.add("evaluation_float")
    quantization_started = False
    active_evaluation_step_id: str | None = None
    for raw_line in persisted_log_text.splitlines():
        normalized_line = raw_line.strip().lower()
        if re.search(r"\bquantiz(?:ing|ation)\b", normalized_line):
            quantization_started = True
        if "evaluating the float" in normalized_line and "model" in normalized_line:
            active_evaluation_step_id = "evaluation_float"
        elif "evaluating the quantized" in normalized_line and "model" in normalized_line:
            active_evaluation_step_id = "evaluation_quantized"

        generic_evaluation_result = bool(
            re.match(r"^\[info\]\s*:?\s*evaluation\b", normalized_line)
            and re.search(r"\b(?:accuracy|loss)\b", normalized_line)
        )
        if generic_evaluation_result or re.search(
            r"\bevaluation complete\b",
            normalized_line,
        ):
            evaluation_step_id = (
                active_evaluation_step_id
                or resolve_contextual_evaluation_step_id(
                    step_ids,
                    quantization_started,
                )
            )
            if evaluation_step_id:
                completed_step_ids.add(evaluation_step_id)
            if "evaluation complete" in normalized_line:
                active_evaluation_step_id = None
    benchmark_step_ids = [
        step_id
        for step_id in step_ids
        if step_id in {"benchmarking", "benchmarking_quantized"}
    ]
    if re.search(r"chain_\w*b\w* complete", normalized_log):
        completed_step_ids.update(benchmark_step_ids)
    else:
        benchmark_completion_count = len(
            re.findall(r"operation finished:\s*benchmarking", normalized_log)
        )
        completed_step_ids.update(
            benchmark_step_ids[:benchmark_completion_count]
        )

    enriched_steps: list[dict[str, Any]] = []
    for step in steps:
        step_id = str(step.get("id") or "")
        if (
            step_id == "evaluation_float"
            and has_quantized_od_evaluation
            and not has_float_od_evaluation
        ):
            continue
        summary = dict(step.get("summary") or {})
        summary.update(persisted_summaries.get(step_id, {}))
        status = step.get("status")
        if status == "pending" and step_id in completed_step_ids:
            status = "success"
        enriched_steps.append({**step, "status": status, "summary": summary})
    return enriched_steps


def build_step_ids_for_operation_mode(operation_mode: str) -> list[str]:
    if operation_mode in CHAIN_STEP_DEFINITIONS:
        return CHAIN_STEP_DEFINITIONS[operation_mode]
    if operation_mode:
        return [operation_mode]
    return []


def extract_run_steps(
    log_text: str,
    operation_mode: str,
    run_status: str = "running",
) -> list[dict[str, Any]]:
    step_ids = build_step_ids_for_operation_mode(operation_mode)
    if not step_ids:
        return []

    lines = log_text.splitlines()
    starts: dict[str, int] = {}
    search_from = 0
    for step_id in step_ids:
        pattern = STEP_START_PATTERNS.get(step_id)
        if pattern is None:
            continue
        for index in range(search_from, len(lines)):
            if pattern.search(lines[index]):
                starts[step_id] = index
                search_from = index + 1
                break

    # A standalone (non-chain) operation mode is a single step. If its start
    # marker was not found (unknown mode, or use-case-specific wording), the
    # whole log is treated as that step instead of leaving it stuck "pending".
    if len(step_ids) == 1 and step_ids[0] not in starts:
        starts[step_ids[0]] = 0

    chain_complete = any(
        CHAIN_COMPLETE_PATTERN.search(line) for line in lines
    )
    started_step_ids = [step_id for step_id in step_ids if step_id in starts]
    run_did_not_finish = run_status in {"failed", "interrupted"}

    steps: list[dict[str, Any]] = []
    for position, step_id in enumerate(step_ids):
        if step_id not in starts:
            later_step_started = any(
                later_step_id in starts
                for later_step_id in step_ids[position + 1:]
            )
            steps.append(
                {
                    "id": step_id,
                    "label": STEP_LABELS.get(
                        step_id, step_id.replace("_", " ").title()
                    ),
                    "status": (
                        "success"
                        if run_status == "success" or later_step_started
                        else "pending"
                    ),
                    "summary": {},
                }
            )
            continue

        start_index = starts[step_id]
        next_start_index = next(
            (
                starts[later_step_id]
                for later_step_id in step_ids[position + 1:]
                if later_step_id in starts
            ),
            None,
        )
        end_index = next_start_index if next_start_index is not None else len(lines)
        step_lines = lines[start_index:end_index]

        is_last_started_step = step_id == started_step_ids[-1]
        if next_start_index is not None or chain_complete:
            status = "success"
        elif is_last_started_step and run_status == "success":
            status = "success"
        elif is_last_started_step and run_did_not_finish:
            status = "failed"
        elif is_last_started_step:
            status = "running"
        else:
            status = "success"

        steps.append(
            {
                "id": step_id,
                "label": STEP_LABELS.get(
                    step_id, step_id.replace("_", " ").title()
                ),
                "status": status,
                "summary": extract_step_summary(step_lines),
            }
        )

    return steps


def extract_run_metric_series(path: Path, source: str) -> list[dict[str, Any]]:
    if not is_training_metric_file(path):
        return []

    try:
        if path.stat().st_size > 2_000_000:
            return []
    except OSError:
        return []

    suffix = path.suffix.lower()
    rows: list[dict[str, Any]] = []

    try:
        if suffix == ".csv":
            with path.open(
                "r",
                encoding="utf-8",
                errors="ignore",
                newline="",
            ) as csv_file:
                rows = list(csv.DictReader(csv_file))[:1000]
        elif suffix == ".json":
            rows = extract_metric_rows_from_json(
                json.loads(path.read_text(encoding="utf-8"))
            )
        elif suffix in {".log", ".txt"}:
            rows = extract_training_log_rows(path)
    except (OSError, json.JSONDecodeError, csv.Error):
        return []

    return build_metric_series_from_rows(rows[:1000], source)


def get_standard_output_parents(working_directory: Path) -> list[Path]:
    return [
        working_directory / "experiments_outputs",
        working_directory / "src" / "experiments_outputs",
        working_directory / "tf" / "src" / "experiments_outputs",
        working_directory / "pytorch" / "src" / "experiments_outputs",
    ]


def snapshot_existing_output_dirs(working_directory: Path) -> list[str]:
    existing_dirs: set[str] = set()
    for parent in get_standard_output_parents(working_directory):
        if not parent.exists() or not parent.is_dir():
            continue
        try:
            children = parent.iterdir()
            for child in children:
                if child.is_dir():
                    existing_dirs.add(str(child.resolve()))
        except OSError:
            continue
    return sorted(existing_dirs)


def get_preexisting_output_dirs(run_payload: dict[str, Any]) -> set[Path]:
    raw_paths = run_payload.get("preexisting_output_dirs")
    if not isinstance(raw_paths, list):
        return set()

    resolved_paths: set[Path] = set()
    for raw_path in raw_paths:
        if not isinstance(raw_path, str) or not raw_path:
            continue
        try:
            resolved_paths.add(Path(raw_path).resolve())
        except OSError:
            continue
    return resolved_paths


def find_run_output_dirs(
    working_directory: Path,
    run_payload: dict[str, Any],
) -> list[Path]:
    """Locate the dated output directory created for THIS run.

    The Model Zoo writes results (confusion matrices, training curves, logs)
    under an ``experiments_outputs/<timestamp>`` folder. Those parents are
    shared across runs, so we only keep the single most recent dated child
    that belongs to the current run.
    """
    created_timestamp = parse_run_created_timestamp(run_payload)
    excluded_paths = get_preexisting_output_dirs(run_payload)

    discovered: list[Path] = []
    for parent in get_standard_output_parents(working_directory):
        discovered.extend(
            get_recent_child_dirs(
                parent,
                created_timestamp,
                excluded_paths,
            )
        )
    return discovered


def read_persisted_run_log(run_payload: dict[str, Any]) -> str:
    working_directory = Path(str(run_payload.get("working_directory", "")))
    candidate_dirs = [
        *extract_output_dirs_from_log(
            run_payload.get("log"),
            working_directory,
        ),
        *find_run_output_dirs(working_directory, run_payload),
        *extract_configured_output_roots(run_payload),
    ]
    seen_dirs: set[Path] = set()
    for candidate_dir in candidate_dirs:
        try:
            resolved_dir = candidate_dir.resolve()
        except OSError:
            resolved_dir = candidate_dir
        if resolved_dir in seen_dirs:
            continue
        seen_dirs.add(resolved_dir)
        log_path = resolved_dir / "stm32ai_main.log"
        try:
            if not log_path.is_file():
                continue
            return read_log_tail(log_path, max_chars=5_000_000)
        except OSError:
            continue
    return ""


def extract_output_dirs_from_log(
    log_text: Any,
    working_directory: Path,
) -> list[Path]:
    """Find the dated output directory the run printed in its own log.

    This is the most reliable way to locate THIS run's results (confusion
    matrices, curves, ...) because the path comes straight from the run itself,
    regardless of how each use case names or configures its output folder.
    """
    if not isinstance(log_text, str) or not log_text.strip():
        return []

    pattern = re.compile(
        r"([^\s'\"]*experiments_outputs[\\/]"
        r"\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})"
    )
    discovered: list[Path] = []
    seen: set[str] = set()
    for match in pattern.findall(log_text):
        cleaned = match.strip().strip("'\")(],")
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        path = Path(cleaned)
        if not path.is_absolute():
            path = working_directory / path
        discovered.append(path)
    return discovered


def get_run_model_artifact_roots(
    run_payload: dict[str, Any],
    output_dirs: list[Path],
) -> list[Path]:
    yaml_config = parse_yaml_mapping_from_text(run_payload.get("yaml_text"))
    general_config = yaml_config.get("general")
    quantization_config = yaml_config.get("quantization")
    saved_models_dir = (
        general_config.get("saved_models_dir", "saved_models")
        if isinstance(general_config, dict)
        else "saved_models"
    )
    quantized_models_dir = (
        quantization_config.get("export_dir", "quantized_models")
        if isinstance(quantization_config, dict)
        else "quantized_models"
    )

    model_dirs: list[Path] = []
    for configured_dir in (saved_models_dir, quantized_models_dir):
        if not isinstance(configured_dir, str) or not configured_dir.strip():
            continue
        configured_path = Path(configured_dir.strip()).expanduser()
        if configured_path.is_absolute():
            model_dirs.append(configured_path)
            continue
        model_dirs.extend(output_dir / configured_path for output_dir in output_dirs)
    return model_dirs


def get_run_artifact_roots(
    run_id: str,
    run_payload: dict[str, Any],
) -> list[Path]:
    run_dir = get_experiment_run_dir(run_id)
    working_directory = Path(str(run_payload.get("working_directory", "")))
    preexisting_output_dirs = get_preexisting_output_dirs(run_payload)
    log_output_dirs = []
    for output_dir in extract_output_dirs_from_log(
        run_payload.get("log"), working_directory
    ):
        try:
            resolved_output_dir = output_dir.resolve()
        except OSError:
            resolved_output_dir = output_dir
        if resolved_output_dir not in preexisting_output_dirs:
            log_output_dirs.append(output_dir)

    discovered_output_dirs = log_output_dirs or [
        *find_run_output_dirs(working_directory, run_payload),
        *extract_configured_output_roots(run_payload),
    ]
    model_output_dirs = get_run_model_artifact_roots(
        run_payload,
        discovered_output_dirs,
    )
    mlflow_roots = extract_configured_mlflow_roots(run_payload)

    return [
        run_dir,
        *model_output_dirs,
        *mlflow_roots,
        working_directory / "outputs",
        working_directory / "output",
        working_directory / "prediction",
        working_directory / "predictions",
        working_directory / "logs",
        working_directory / "runs",
        working_directory / "tensorboard",
        working_directory / "mlruns",
        *discovered_output_dirs,
    ]


def infer_artifact_step_id(
    path: Path,
    relative_path: str,
    operation_mode: str,
) -> str | None:
    step_ids = build_step_ids_for_operation_mode(operation_mode)
    if len(step_ids) == 1:
        return step_ids[0]

    normalized_path = f"{relative_path} {path.name}".lower().replace("-", "_")
    if "quant" in normalized_path:
        if any(token in normalized_path for token in ("confusion", "eval", "metric")):
            if "evaluation_quantized" in step_ids:
                return "evaluation_quantized"
        if "quantization" in step_ids:
            return "quantization"
    if any(token in normalized_path for token in ("benchmark", "stm32", "board")):
        if "benchmarking_quantized" in step_ids and "quant" in normalized_path:
            return "benchmarking_quantized"
        if "benchmarking" in step_ids:
            return "benchmarking"
    if any(token in normalized_path for token in ("deploy", "getting_started")):
        if "deployment" in step_ids:
            return "deployment"
    if any(token in normalized_path for token in ("confusion", "evaluation", "validation")):
        if "evaluation_float" in step_ids:
            return "evaluation_float"
    if any(
        token in normalized_path
        for token in ("train", "history", "curve", "learning", "loss", "accuracy")
    ):
        if "training" in step_ids:
            return "training"

    # Model diagrams and other generic figures are normally generated during
    # training. Keep ambiguous files global when the chain has no training step.
    return "training" if "training" in step_ids else None


def is_path_inside_root(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def resolve_run_artifact_file(run_id: str, artifact_path: str) -> Path | None:
    run_payload = refresh_experiment_run(run_id)
    if run_payload is None or not artifact_path:
        return None

    try:
        resolved_path = Path(artifact_path).resolve()
    except OSError:
        return None

    if not resolved_path.exists() or not resolved_path.is_file():
        return None

    for root in get_run_artifact_roots(run_id, run_payload):
        try:
            resolved_root = root.resolve()
        except OSError:
            continue
        if is_path_inside_root(resolved_path, resolved_root):
            return resolved_path

    return None


def iter_limited_run_files(
    root: Path,
    max_depth: int = 4,
    max_files: int = 200,
):
    if not root.exists() or not root.is_dir():
        return

    ranked_files: list[tuple[int, float, str, Path]] = []
    root_parts = len(root.parts)
    for current_root, dir_names, file_names in os.walk(root):
        current_path = Path(current_root)
        depth = len(current_path.parts) - root_parts
        if depth >= max_depth:
            dir_names[:] = []
        else:
            dir_names[:] = sorted(
                name for name in dir_names if name.lower() != "mlruns"
            )

        for file_name in sorted(file_names):
            file_path = current_path / file_name
            artifact_type = classify_run_artifact(file_path)
            is_tensorboard_event = file_name.startswith(
                "events.out.tfevents"
            )
            if artifact_type == "file" and not is_tensorboard_event:
                continue

            if is_tensorboard_event:
                priority = 0
            elif artifact_type == "model":
                priority = 2 if is_intermediate_model_artifact(file_path) else 1
            elif artifact_type in {"image", "confusion-matrix"}:
                priority = 3
            elif artifact_type == "report":
                priority = 4
            else:
                priority = 5

            try:
                modified_at = file_path.stat().st_mtime
            except OSError:
                modified_at = 0
            ranked_files.append(
                (priority, -modified_at, str(file_path), file_path)
            )

    for _, _, _, file_path in sorted(ranked_files)[:max_files]:
        yield file_path


def build_run_artifact_payload(run_id: str) -> dict[str, Any] | None:
    run_payload = refresh_experiment_run(run_id)
    if run_payload is None:
        return None

    candidate_roots = get_run_artifact_roots(run_id, run_payload)

    seen_roots: set[Path] = set()
    seen_files: set[Path] = set()
    artifacts: list[dict[str, Any]] = []
    dashboards: list[dict[str, str]] = []
    metrics: list[dict[str, str]] = []
    metric_series: list[dict[str, Any]] = []
    operation_mode = extract_operation_mode_from_yaml_text(
        run_payload.get("yaml_text")
    )
    show_training_metric_series = should_show_training_metric_series(
        run_payload.get("use_case"),
        operation_mode,
    )

    live_log_text = str(run_payload.get("log") or "")
    run_steps = run_payload.get("steps") or extract_run_steps(
        live_log_text,
        operation_mode,
        str(run_payload.get("status") or "running"),
    )
    completed_step_ids = {
        str(step.get("id"))
        for step in run_steps
        if step.get("status") == "success"
    }
    run_created_timestamp = parse_run_created_timestamp(run_payload)
    prediction_tables = extract_prediction_tables_from_log(live_log_text)
    live_series = (
        build_live_run_metric_series(live_log_text)
        if show_training_metric_series
        else []
    )
    metric_series.extend(live_series)
    for item in live_series:
        points = item.get("points", [])
        if points:
            metrics.append(
                {
                    "label": str(item.get("label", "Metric")),
                    "value": f"{points[-1].get('y', 0):.4g}",
                }
            )

    for root in candidate_roots:
        try:
            resolved_root = root.resolve()
        except OSError:
            continue
        if resolved_root in seen_roots or not resolved_root.exists():
            continue
        # Skip roots nested inside an already-scanned root so their files are
        # not walked (and surfaced) a second time.
        if any(
            is_path_inside_root(resolved_root, seen) for seen in seen_roots
        ):
            continue
        seen_roots.add(resolved_root)

        root_name = resolved_root.name.lower()
        if root_name == "mlruns":
            dashboards.append(
                {
                    "label": "MLflow",
                    "type": "mlflow",
                    "path": str(resolved_root),
                }
            )
            # The MLflow store keeps every experiment/run as a tree of tiny
            # metric/param/tag files. Surface it as a single dashboard link
            # instead of enumerating hundreds of internal files here.
            continue

        has_tensorboard_events = False
        for file_path in iter_limited_run_files(resolved_root):
            # Never surface MLflow's internal storage (nested mlruns), it is
            # noise for a run results view.
            if "mlruns" in (part.lower() for part in file_path.parts):
                continue
            try:
                resolved_file = file_path.resolve()
            except OSError:
                resolved_file = file_path
            # Avoid listing the same physical file more than once when several
            # candidate roots point at overlapping locations.
            if resolved_file in seen_files:
                continue
            seen_files.add(resolved_file)

            if file_path.name.startswith("events.out.tfevents"):
                has_tensorboard_events = True

            artifact_type = classify_run_artifact(file_path)
            if artifact_type == "file" and file_path.suffix.lower() in {
                ".pyc",
                ".lock",
            }:
                continue

            relative_path = str(file_path.relative_to(resolved_root))
            discovered_series = (
                extract_run_metric_series(
                    file_path,
                    f"{resolved_root.name}/{relative_path}",
                )
                if show_training_metric_series
                else []
            )
            metric_series.extend(discovered_series)
            for item in discovered_series:
                points = item.get("points", [])
                if points:
                    metrics.append(
                        {
                            "label": str(item.get("label", "Metric")),
                            "value": f"{points[-1].get('y', 0):.4g}",
                        }
                    )

            if artifact_type == "data":
                if file_path.suffix.lower() == ".log":
                    # Log files belong to the dedicated Logs panel, not the
                    # results grid (e.g. stm32ai_main.log).
                    continue
                if is_prediction_output_artifact(
                    file_path,
                    relative_path,
                    resolved_root.name,
                    operation_mode,
                ):
                    artifact_type = "prediction"
                elif is_training_metric_file(file_path):
                    # Already surfaced as a metric curve, avoid duplicating it.
                    continue
                elif file_path.suffix.lower() in {".yaml", ".yml"}:
                    # Configuration dumps are not run results.
                    continue
                elif file_path.name in {"metadata.json", "run.log"}:
                    continue
                else:
                    # Keep generic result files (evaluation, benchmarking, ...)
                    # so non-training modes still expose their outputs.
                    artifact_type = "data"

            if artifact_type == "model":
                if is_intermediate_model_artifact(file_path):
                    continue
                try:
                    model_modified_at = file_path.stat().st_mtime
                except OSError:
                    continue
                if (
                    run_created_timestamp is not None
                    and model_modified_at < run_created_timestamp - 1
                ):
                    continue
                artifact_type = classify_model_artifact(file_path)

            if artifact_type == "file":
                # Raw/binary files (e.g. TensorBoard event files) are noise in
                # the results grid; TensorBoard is exposed via its dashboard.
                continue

            try:
                artifact_size_bytes = file_path.stat().st_size
            except OSError:
                artifact_size_bytes = 0

            artifacts.append(
                {
                    "label": file_path.name,
                    "type": artifact_type,
                    "path": str(file_path),
                    "relativePath": relative_path,
                    "source": resolved_root.name,
                    "sizeMb": round(artifact_size_bytes / (1024 * 1024), 2),
                    "stepId": (
                        infer_artifact_step_id(
                            file_path,
                            relative_path,
                            operation_mode,
                        )
                        if artifact_type in {"image", "confusion-matrix"}
                        else None
                    ),
                }
            )

        if has_tensorboard_events:
            dashboards.append(
                {
                    "label": "TensorBoard",
                    "type": "tensorboard",
                    "path": str(resolved_root),
                }
            )

    artifacts = select_run_model_artifacts(artifacts, completed_step_ids)
    return {
        "runId": run_id,
        "metrics": metrics[:12],
        "series": metric_series[:24],
        "predictionTables": prediction_tables,
        "artifacts": artifacts[:200],
        "dashboards": dashboards,
    }


def refresh_experiment_run(run_id: str) -> dict[str, Any] | None:
    run_state = EXPERIMENT_RUNS.get(run_id)
    if run_state is None:
        stored_metadata = load_run_metadata(run_id)
        if stored_metadata is None:
            return None

        recovered_metadata = recover_stored_run_state(
            run_id,
            stored_metadata,
        )
        log_path = get_experiment_run_dir(run_id) / "run.log"
        yaml_path = Path(str(recovered_metadata.get("yaml_path", "")))
        hardware_info = (
            recovered_metadata.get("hardware_info")
            or get_host_hardware_info()
        )
        log_text = read_log_tail(log_path)
        recovered_operation_mode = extract_operation_mode_from_yaml_text(
            read_text_preview(yaml_path)
        )
        recovered_payload = {
            **recovered_metadata,
            "hardware_info": hardware_info,
            "live_snapshot": get_live_hardware_snapshot(hardware_info),
            "log": log_text,
            "metric_series": (
                build_live_run_metric_series(log_text)
                if should_show_training_metric_series(
                    recovered_metadata.get("use_case"),
                    recovered_operation_mode,
                )
                else []
            ),
            "yaml_text": read_text_preview(yaml_path),
        }
        recovered_steps = extract_run_steps(
            log_text,
            recovered_operation_mode,
            str(recovered_metadata.get("status") or "running"),
        )
        persisted_log_text = read_persisted_run_log(recovered_payload)
        recovered_payload["steps"] = merge_persisted_step_summaries(
            recovered_steps,
            persisted_log_text or log_text,
        )
        return recovered_payload

    process = run_state.get("process")
    exit_code = process.poll() if process else run_state.get("exit_code")
    if run_state.get("stop_reason"):
        status = "interrupted"
    elif exit_code is None:
        status = "running"
    elif exit_code == 0:
        status = "success"
    else:
        status = "failed"

    run_state["status"] = status
    run_state["exit_code"] = exit_code
    if status != "running" and not run_state.get("finished_at"):
        run_state["finished_at"] = datetime.now(timezone.utc).isoformat()

    metadata = {
        key: value
        for key, value in run_state.items()
        if key != "process"
    }
    write_run_metadata(run_id, metadata)

    log_path = Path(str(run_state.get("log_path", "")))
    yaml_path = Path(str(run_state.get("yaml_path", "")))
    hardware_info = run_state.get("hardware_info") or get_host_hardware_info()
    log_text = read_log_tail(log_path)
    operation_mode = extract_operation_mode_from_yaml_text(
        read_text_preview(yaml_path)
    )
    refreshed_payload = {
        **metadata,
        "hardware_info": hardware_info,
        "live_snapshot": get_live_hardware_snapshot(hardware_info),
        "log": log_text,
        "metric_series": (
            build_live_run_metric_series(log_text)
            if should_show_training_metric_series(
                run_state.get("use_case"),
                operation_mode,
            )
            else []
        ),
        "yaml_text": read_text_preview(yaml_path),
    }
    persisted_log_text = read_persisted_run_log(refreshed_payload)
    refreshed_payload["steps"] = merge_persisted_step_summaries(
        extract_run_steps(log_text, operation_mode, status),
        persisted_log_text or log_text,
    )
    return refreshed_payload


def build_experiment_page_url(run_id: str) -> str:
    public_url = os.environ.get(
        "YAML_GENERATOR_PUBLIC_URL",
        request.url_root,
    ).rstrip("/")
    return f"{public_url}/st-edge-ai-model-configurator/runs/{run_id}"


def requires_developer_cloud_credentials(config: dict[str, Any]) -> bool:
    tools = config.get("tools")
    if not isinstance(tools, dict):
        return False

    for tool_name in ("stedgeai", "stm32ai"):
        tool_config = tools.get(tool_name)
        if not isinstance(tool_config, dict):
            continue
        on_cloud = tool_config.get("on_cloud")
        if on_cloud is True or str(on_cloud).strip().lower() == "true":
            return True

    return False


def get_request_developer_cloud_credentials(
    payload: dict[str, Any],
) -> tuple[str, str] | None:
    credentials = payload.get("developerCloudCredentials")
    if not isinstance(credentials, dict):
        return None

    username = str(credentials.get("username") or "").strip()
    password = credentials.get("password")
    if not username or not isinstance(password, str) or not password:
        return None

    return username, password


def launch_experiment_run(
    use_case: str,
    framework: str,
    yaml_text: str,
    filename: str,
    developer_cloud_credentials: tuple[str, str] | None = None,
) -> tuple[str, dict[str, Any]]:
    script_path = resolve_use_case_entry_script(use_case)
    if script_path is None:
        raise FileNotFoundError(
            f"Unable to locate stm32ai_main.py for use case {use_case}."
        )

    run_id = build_experiment_run_id(use_case)
    run_dir = get_experiment_run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    yaml_filename = Path(filename).name or "generated_config.yaml"
    if not yaml_filename.lower().endswith(".yaml"):
        yaml_filename = f"{yaml_filename}.yaml"

    yaml_path = run_dir / yaml_filename
    yaml_path.write_text(yaml_text, encoding="utf-8")
    yaml_sha256 = compute_yaml_sha256(yaml_text)
    created_at = datetime.now(timezone.utc).isoformat()
    preexisting_output_dirs = snapshot_existing_output_dirs(
        script_path.parent
    )

    log_path = run_dir / "run.log"
    command = [
        sys.executable,
        "-u",
        script_path.name,
        "--config-path",
        str(run_dir),
        "--config-name",
        yaml_filename,
    ]

    process_environment = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
    }
    if developer_cloud_credentials is not None:
        username, password = developer_cloud_credentials
        process_environment["stmai_username"] = username
        process_environment["stmai_password"] = password

    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(
            "Launching experiment\n"
            f"Use case: {use_case}\n"
            f"Working directory: {script_path.parent}\n"
            f"Command: {' '.join(command)}\n"
            f"YAML: {yaml_path}\n\n"
            f"Experiment page: {build_experiment_page_url(run_id)}\n\n"
        )
        log_file.flush()
        process = subprocess.Popen(
            command,
            cwd=script_path.parent,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=process_environment,
        )

    run_state = {
        "run_id": run_id,
        "use_case": use_case,
        "framework": normalize_catalog_framework(framework),
        "status": "running",
        "exit_code": None,
        "pid": process.pid,
        "created_at": created_at,
        "command": command,
        "command_text": " ".join(command),
        "script_path": str(script_path),
        "hardware_info": get_host_hardware_info(),
        "working_directory": str(script_path.parent),
        "yaml_path": str(yaml_path),
        "yaml_sha256": yaml_sha256,
        "log_path": str(log_path),
        "preexisting_output_dirs": preexisting_output_dirs,
        "process": process,
    }
    EXPERIMENT_RUNS[run_id] = run_state
    write_run_metadata(
        run_id,
        {
            key: value
            for key, value in run_state.items()
            if key != "process"
        },
    )
    return run_id, run_state


app = Dash(
    __name__,
    suppress_callback_exceptions=True,
    assets_folder=str(ASSETS_DIR),
    assets_url_path="/assets",
)
app.title = "STM32AI YAML Generator"


def print_experiment_page_url(run_id: str) -> None:
    message = f"Experiment page: {build_experiment_page_url(run_id)}"
    print(message, flush=True)
    if os.environ.get("YAML_GENERATOR_RUN_URL_TTY") == "1":
        try:
            with open("/dev/tty", "w", encoding="utf-8") as terminal:
                terminal.write(f"\n{message}\n")
                terminal.flush()
        except OSError:
            pass


@app.server.get("/api/runs")
def get_recent_runs():
    raw_limit = request.args.get("limit", "40")
    try:
        limit = max(1, min(int(raw_limit), 100))
    except ValueError:
        limit = 40

    return jsonify({"runs": list_stored_runs(limit)})


@app.server.get("/api/runs/<run_id>")
def get_run_status(run_id: str):
    try:
        run_payload = refresh_experiment_run(run_id)
    except Exception as exc:
        return jsonify({"error": f"Unable to load run status: {exc}"}), 500

    if run_payload is None:
        return jsonify({"error": "Run not found."}), 404
    return jsonify(run_payload)


@app.server.post("/api/runs/<run_id>/stop")
def stop_run(run_id: str):
    try:
        run_payload = refresh_experiment_run(run_id)
        if run_payload is None:
            return jsonify({"error": "Run not found."}), 404

        if run_payload.get("status") != "running":
            return jsonify(run_payload)

        run_state = EXPERIMENT_RUNS.get(run_id)
        if run_state is None:
            stored_metadata = load_run_metadata(run_id)
            if stored_metadata is None:
                return jsonify({"error": "Run not found."}), 404
            run_state = recover_stored_run_state(run_id, stored_metadata)

        stop_experiment_run(
            run_id,
            run_state,
            "Stopped by the user.",
        )
        stopped_payload = refresh_experiment_run(run_id)
    except Exception as exc:
        return jsonify({"error": f"Unable to stop the experiment: {exc}"}), 500

    return jsonify(stopped_payload or run_state)


@app.server.get("/api/runs/<run_id>/artifacts")
def get_run_artifacts(run_id: str):
    try:
        artifact_payload = build_run_artifact_payload(run_id)
    except Exception as exc:
        return jsonify(
            {
                "artifacts": [],
                "dashboards": [],
                "error": f"Unable to scan run outputs: {exc}",
                "metrics": [],
                "runId": run_id,
            }
        ), 200

    if artifact_payload is None:
        return jsonify({"error": "Run not found."}), 404
    return jsonify(artifact_payload)


@app.server.get("/api/runs/<run_id>/artifact-file")
def get_run_artifact_file(run_id: str):
    artifact_path = request.args.get("path", "")
    resolved_path = resolve_run_artifact_file(run_id, artifact_path)
    if resolved_path is None:
        return jsonify({"error": "Artifact not found."}), 404

    return send_from_directory(resolved_path.parent, resolved_path.name)


@app.server.post("/api/runs/<run_id>/relaunch")
def relaunch_run(run_id: str):
    try:
        run_payload = refresh_experiment_run(run_id)
        if run_payload is None:
            return jsonify({"error": "Run not found."}), 404

        if run_payload.get("status") == "running":
            return jsonify({"error": "This experiment is already running."}), 409

        use_case = run_payload.get("use_case")
        yaml_text = run_payload.get("yaml_text")
        yaml_path = Path(
            str(run_payload.get("yaml_path", "generated_config.yaml"))
        )
        filename = yaml_path.name or "generated_config.yaml"

        if not isinstance(use_case, str) or not use_case.strip():
            return (
                jsonify(
                    {"error": "Unable to resolve the use case for this run."}
                ),
                400,
            )

        if not isinstance(yaml_text, str) or not yaml_text.strip():
            return (
                jsonify(
                    {
                        "error": "Unable to reload the YAML used for this run."
                    }
                ),
                400,
            )

        framework = normalize_catalog_framework(
            run_payload.get("framework")
        )
        available_frameworks = discover_frameworks_for_use_case(use_case)
        if framework not in available_frameworks:
            framework = infer_framework_from_config(
                parse_yaml_mapping_from_text(yaml_text),
                available_frameworks,
            )

        relaunched_run_id, _ = launch_experiment_run(
            use_case,
            framework,
            yaml_text,
            filename,
        )
        print_experiment_page_url(relaunched_run_id)
    except OSError as exc:
        return (
            jsonify(
                {
                    "error": f"Unable to relaunch the experiment: {exc}"
                }
            ),
            500,
        )
    except Exception as exc:  # pragma: no cover
        return (
            jsonify(
                {
                    "error": "Unexpected error while relaunching the experiment.",
                    "details": [str(exc)],
                }
            ),
            500,
        )

    return jsonify(
        {
            "runId": relaunched_run_id,
            "runUrl": f"/st-edge-ai-model-configurator/runs/{relaunched_run_id}",
            "message": "Experiment relaunched in a new tab.",
        }
    )


@app.server.get("/api/health")
def get_api_health():
    return jsonify({"status": "ok"})


@app.server.post("/api/path-picker")
def open_native_path_picker():
    payload = request.get_json(silent=True) or {}
    picker_kind = str(payload.get("kind") or "").strip().lower()
    if picker_kind not in {"any", "file", "directory"}:
        return jsonify({"error": "Unsupported path picker kind."}), 400

    current_path = str(payload.get("currentPath") or "").strip()
    try:
        picker_process = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("path_picker.py")),
                picker_kind,
                current_path,
            ],
            capture_output=True,
            check=False,
            creationflags=(
                subprocess.CREATE_NO_WINDOW
                if platform.system() == "Windows"
                else 0
            ),
            text=True,
        )
        picker_result = json.loads(picker_process.stdout or "{}")
    except (OSError, json.JSONDecodeError) as exc:
        return (
            jsonify(
                {
                    "error": "The native path picker is unavailable.",
                    "details": [str(exc)],
                }
            ),
            503,
        )

    picker_error = str(picker_result.get("error") or "").strip()
    if picker_process.returncode != 0 or picker_error:
        error_details = picker_error or picker_process.stderr.strip()
        return (
            jsonify(
                {
                    "error": "The native path picker is unavailable.",
                    "details": [error_details or "Picker process failed."],
                }
            ),
            503,
        )

    selected_path = str(picker_result.get("path") or "").strip()
    if picker_result.get("canceled") or not selected_path:
        return jsonify({"canceled": True})

    return jsonify({"path": str(Path(selected_path).resolve())})


@app.server.get("/api/react-form")
def get_react_form_payload():
    resolved_selection = resolve_react_editor_selection(
        request.args.get("use_case"),
        request.args.get("framework"),
        request.args.get("operation_mode"),
    )
    if resolved_selection is None:
        return (
            jsonify(
                {
                    "error": (
                        "No supported use cases found in the SQLite catalog "
                        "or config_file_examples folders. Check "
                        "common/catalog/modelzoo_catalog.sqlite and local template "
                        "directories."
                    )
                }
            ),
            404,
        )

    use_case, framework, operation_mode = resolved_selection
    editor_state = build_react_editor_state(
        use_case,
        framework,
        operation_mode,
    )
    return jsonify(build_react_public_payload(editor_state))


@app.server.post("/api/react-form/load")
def load_react_form_payload():
    payload = request.get_json(silent=True) or {}

    yaml_text = payload.get("yamlText")
    if not isinstance(yaml_text, str) or not yaml_text.strip():
        return jsonify(
            {
                "loadedFilename": str(
                    payload.get("filename") or "uploaded.yaml"
                ),
                "rawYamlText": yaml_text if isinstance(yaml_text, str) else "",
                "validationErrors": ["The uploaded YAML file is empty."],
            }
        )

    try:
        uploaded_config = yaml.safe_load(yaml_text) or {}
    except yaml.YAMLError as exc:
        return jsonify(
            {
                "loadedFilename": str(
                    payload.get("filename") or "uploaded.yaml"
                ),
                "rawYamlText": yaml_text,
                "validationErrors": [f"Unable to parse YAML: {exc}"],
            }
        )

    if not isinstance(uploaded_config, dict):
        return jsonify(
            {
                "loadedFilename": str(
                    payload.get("filename") or "uploaded.yaml"
                ),
                "rawYamlText": yaml_text,
                "validationErrors": [
                    "The uploaded YAML must contain a top-level mapping."
                ],
            }
        )

    use_case = payload.get("useCase")
    if (
        not isinstance(use_case, str)
        or use_case not in get_supported_use_cases()
    ):
        return jsonify(
            {
                "loadedFilename": str(
                    payload.get("filename") or "uploaded.yaml"
                ),
                "rawYamlText": yaml_text,
                "validationErrors": [
                    "Select a supported use case before importing the "
                    "YAML file."
                ],
            }
        )

    framework_names = discover_frameworks_for_use_case(use_case)
    requested_framework = payload.get("framework")
    selected_framework = (
        requested_framework
        if isinstance(requested_framework, str)
        and requested_framework in framework_names
        else infer_framework_from_config(
            uploaded_config,
            framework_names,
        )
    )
    operation_mode_names = get_available_operation_modes(
        use_case,
        selected_framework,
    )
    if not operation_mode_names:
        return (
            jsonify(
                {
                    "error": (
                        "No operation modes were found for this use case."
                    )
                }
            ),
            404,
        )

    def build_uploaded_editor_payload(
        editor_operation_mode: str,
        validation_errors: list[str],
        public_operation_mode: str | None = None,
    ):
        template_config, _ = prepare_template(
            use_case,
            selected_framework,
            editor_operation_mode,
        )
        prepared_config = reorder_mapping_like_template(
            deep_copy_data(uploaded_config),
            template_config,
        )
        metadata = {
            "framework_note": "",
            "base_template": "",
            "custom_configuration": True,
            "mode_template": "",
            "loaded_filename": str(
                payload.get("filename") or "uploaded.yaml"
            ),
            "loaded_operation_mode": str(
                uploaded_config.get("operation_mode") or ""
            ),
            "template_sections": sorted(prepared_config.keys()),
            "template_comments": extract_yaml_comments(yaml_text),
        }
        editor_state = build_react_editor_state(
            use_case,
            selected_framework,
            editor_operation_mode,
            config_override=prepared_config,
            metadata_override=metadata,
        )
        public_payload = build_react_public_payload(editor_state)
        if public_operation_mode is not None:
            public_payload["operationMode"] = public_operation_mode
            for field_node in flatten_react_form_fields(
                public_payload["sections"]
            ):
                if field_node.get("path") == "operation_mode":
                    field_node["value"] = public_operation_mode
        public_payload["validationErrors"] = validation_errors
        public_payload["importedConfig"] = prepared_config
        import_report = build_yaml_import_report(
            prepared_config,
            template_config,
        )
        public_payload["importReport"] = import_report
        return jsonify(public_payload)

    uploaded_operation_mode = str(
        uploaded_config.get("operation_mode") or ""
    ).strip()
    if not uploaded_operation_mode:
        return build_uploaded_editor_payload(
            operation_mode_names[0],
            [
                "Missing required field: operation_mode. Select an "
                "operation mode above to add it to the YAML."
            ],
            public_operation_mode="",
        )

    if uploaded_operation_mode not in operation_mode_names:
        return build_uploaded_editor_payload(
            operation_mode_names[0],
            [
                f"Unsupported operation_mode '{uploaded_operation_mode}' "
                "for the detected configuration."
            ],
        )

    parser_error = validate_yaml_with_use_case_parser(
        yaml_text,
        use_case,
        selected_framework,
    )
    if parser_error:
        return jsonify(
            {
                "loadedFilename": str(
                    payload.get("filename") or "uploaded.yaml"
                ),
                "rawYamlText": yaml_text,
                "validationErrors": [parser_error],
            }
        )

    return build_uploaded_editor_payload(
        uploaded_operation_mode,
        [],
    )


@app.server.post("/api/react-form/update")
def update_react_form_payload():
    payload = request.get_json(silent=True) or {}
    resolved_selection = resolve_react_editor_selection(
        payload.get("useCase"),
        payload.get("framework"),
        payload.get("operationMode"),
    )
    if resolved_selection is None:
        return (
            jsonify(
                {
                    "error": "Unable to resolve the current editor selection."
                }
            ),
            400,
        )

    use_case, framework, operation_mode = resolved_selection
    form_values = payload.get("formValues")
    if (
        use_case == "time_series_regression"
        and payload.get("changedPath") == "operation_mode"
        and isinstance(form_values, dict)
    ):
        form_values = {
            field_path: value
            for field_path, value in form_values.items()
            if not str(field_path).startswith("dataset.")
            or field_path == "dataset.dataset_name"
        }
    selected_dataset_name = ""
    if isinstance(form_values, dict):
        selected_dataset_name = str(
            form_values.get("dataset.dataset_name", "")
        ).strip().lower()
    preserve_object_detection_values = (
        use_case == "object_detection"
        and normalize_catalog_framework(framework) == "tensorflow"
    )
    should_clear_class_metadata = (
        not preserve_object_detection_values
        and (
            payload.get("changedPath") == "dataset.dataset_name"
            or (
                payload.get("changedPath") == "model.model_name"
                and selected_dataset_name != "custom"
            )
        )
    )
    if (
        should_clear_class_metadata
        and isinstance(form_values, dict)
        and payload.get("preserveImportedConfig") is not True
    ):
        form_values = deep_copy_data(form_values)
        if payload.get("changedPath") == "dataset.dataset_name":
            form_values = {
                field_path: value
                for field_path, value in form_values.items()
                if not str(field_path).startswith("dataset.")
                or field_path == "dataset.dataset_name"
            }
        for field_path in DATASET_CLASS_METADATA_KEYS:
            form_values.pop(field_path, None)

    preserve_imported_config = (
        payload.get("preserveImportedConfig") is True
    )
    imported_yaml_text = payload.get("yamlText")
    metadata_override = None
    if preserve_imported_config and isinstance(imported_yaml_text, str):
        imported_config = payload.get("importedConfig")
        imported_sections = (
            sorted(imported_config.keys())
            if isinstance(imported_config, dict)
            else []
        )
        metadata_override = {
            "framework_note": "",
            "base_template": "",
            "custom_configuration": True,
            "mode_template": "",
            "template_sections": imported_sections,
            "template_comments": extract_yaml_comments(
                imported_yaml_text
            ),
        }

    config, errors, metadata = resolve_react_current_config(
        use_case,
        framework,
        operation_mode,
        form_values,
        metadata_override=metadata_override,
        imported_config=payload.get("importedConfig"),
        preserve_imported_config=preserve_imported_config,
        use_destination_template_defaults=(
            payload.get("changedPath") == "operation_mode"
        ),
    )
    if errors:
        return jsonify(
            {
                "error": (
                    "Unable to refresh the form while some fields contain invalid values."
                ),
                "details": errors,
            }
        ), 400

    if config is None:
        return (
            jsonify(
                {
                    "error": "No YAML configuration is currently available to update."
                }
            ),
            400,
        )

    config = apply_react_dynamic_config_guidance(
        config,
        use_case,
        framework,
        operation_mode,
        payload.get("changedPath"),
    )
    if (
        use_case == "time_series_regression"
        and payload.get("changedPath") == "dataset.dataset_name"
        and isinstance(form_values, dict)
    ):
        selected_dataset_name = str(
            form_values.get("dataset.dataset_name", "")
        ).strip()
        if selected_dataset_name:
            dataset_config = config.setdefault("dataset", {})
            if not isinstance(dataset_config, dict):
                dataset_config = {}
                config["dataset"] = dataset_config
            dataset_config["dataset_name"] = selected_dataset_name
            config = apply_time_series_regression_dataset_schema(
                config,
                operation_mode,
            )
    config = inject_quantization_operating_mode_field(
        config,
        use_case,
        framework,
    )

    imported_config = preserve_imported_config
    validation_errors: list[str] = []
    import_report = None
    display_config = config
    if imported_config:
        template_config, _ = prepare_template(
            use_case,
            framework,
            operation_mode,
        )
        import_report = build_yaml_import_report(config, template_config)
        parser_error = validate_yaml_with_use_case_parser(
            dump_yaml(config),
            use_case,
            framework,
        )
        if parser_error:
            validation_errors.append(parser_error)
        display_config = config

    editor_state = build_react_editor_state(
        use_case,
        framework,
        operation_mode,
        config_override=display_config,
        metadata_override=metadata,
    )
    public_payload = build_react_public_payload(editor_state)
    if imported_config:
        public_payload["importedConfig"] = config
        public_payload["importReport"] = import_report
        public_payload["validationErrors"] = validation_errors
    return jsonify(public_payload)


@app.server.post("/api/react-form/augmentation")
def update_react_augmentation_payload():
    payload = request.get_json(silent=True) or {}
    resolved_selection = resolve_react_editor_selection(
        payload.get("useCase"),
        payload.get("framework"),
        payload.get("operationMode"),
    )
    if resolved_selection is None:
        return (
            jsonify(
                {
                    "error": "Unable to resolve the current editor selection."
                }
            ),
            400,
        )

    use_case, framework, operation_mode = resolved_selection
    form_values = payload.get("formValues")
    action = payload.get("action")
    technique = payload.get("technique")
    if (
        action == "remove"
        and isinstance(technique, str)
        and isinstance(form_values, dict)
    ):
        technique_prefix = f"data_augmentation.{technique}."
        technique_path = f"data_augmentation.{technique}"
        form_values = {
            path: value
            for path, value in form_values.items()
            if path != technique_path
            and not (
                isinstance(path, str)
                and path.startswith(technique_prefix)
            )
        }

    config, errors, metadata = resolve_react_current_config(
        use_case,
        framework,
        operation_mode,
        form_values,
    )
    if errors:
        return jsonify(
            {
                "error": (
                    "Unable to update data augmentation while some fields "
                    "contain invalid values."
                ),
                "details": errors,
            }
        ), 400

    if config is None:
        return (
            jsonify(
                {
                    "error": (
                        "No YAML configuration is currently available to "
                        "update."
                    )
                }
            ),
            400,
        )

    next_config, mutation_error = mutate_react_augmentation_config(
        config,
        use_case,
        framework,
        action,
        technique,
        payload.get("selectedTechnique"),
    )
    if mutation_error:
        return jsonify({"error": mutation_error}), 400

    if next_config is None:
        return (
            jsonify({"error": "Unable to update data augmentation."}),
            400,
        )

    editor_state = build_react_editor_state(
        use_case,
        framework,
        operation_mode,
        config_override=next_config,
        metadata_override=metadata,
    )
    return jsonify(build_react_public_payload(editor_state))


@app.server.post("/api/react-form/save")
def save_react_form_payload():
    payload = request.get_json(silent=True) or {}
    resolved_selection = resolve_react_editor_selection(
        payload.get("useCase"),
        payload.get("framework"),
        payload.get("operationMode"),
    )
    if resolved_selection is None:
        return (
            jsonify(
                {
                    "error": "Unable to resolve the current editor selection."
                }
            ),
            400,
        )

    use_case, framework, operation_mode = resolved_selection
    config, errors, metadata = resolve_react_current_config(
        use_case,
        framework,
        operation_mode,
        payload.get("formValues"),
        imported_config=payload.get("importedConfig"),
        preserve_imported_config=(
            payload.get("preserveImportedConfig") is True
        ),
    )
    if errors:
        return jsonify(
            {
                "error": (
                    "Unable to save while some fields contain invalid values."
                ),
                "details": errors,
            }
        ), 400

    if config is None:
        return (
            jsonify(
                {
                    "error": (
                        "No YAML configuration is currently available to save."
                    )
                }
            ),
            400,
        )

    if payload.get("omitOperationMode") is True:
        config.pop("operation_mode", None)
    else:
        selected_operation_mode = str(
            payload.get("operationMode") or ""
        ).strip()
        if selected_operation_mode:
            config["operation_mode"] = selected_operation_mode

    if payload.get("preserveImportedConfig") is not True:
        config = sanitize_config_for_operation_template(
            config,
            use_case,
            framework,
            preserve_dataset_fields=bool(
                metadata.get(
                    "preserve_dataset_fields"
                )
            ),
        )
    config = normalize_dataset_class_metadata(config)
    config = place_operation_mode_after_general(config)
    yaml_text = dump_yaml(config)
    filename = build_download_filename(
        use_case,
        framework,
        config,
        metadata,
    )
    return jsonify({"filename": filename, "yamlText": yaml_text})


@app.server.post("/api/react-form/launch")
def launch_react_form_experiment():
    payload = request.get_json(silent=True) or {}
    resolved_selection = resolve_react_editor_selection(
        payload.get("useCase"),
        payload.get("framework"),
        payload.get("operationMode"),
    )
    if resolved_selection is None:
        return (
            jsonify(
                {
                    "error": "Unable to resolve the current editor selection."
                }
            ),
            400,
        )

    use_case, framework, operation_mode = resolved_selection
    preserve_imported_config = (
        payload.get("preserveImportedConfig") is True
        or isinstance(payload.get("importedConfig"), dict)
    )
    config, errors, metadata = resolve_react_current_config(
        use_case,
        framework,
        operation_mode,
        payload.get("formValues"),
        imported_config=payload.get("importedConfig"),
        preserve_imported_config=preserve_imported_config,
    )
    if errors:
        return jsonify(
            {
                "error": (
                    "Unable to launch while some fields contain invalid "
                    "values."
                ),
                "details": errors,
            }
        ), 400

    if config is None:
        return (
            jsonify(
                {
                    "error": (
                        "No YAML configuration is currently available "
                        "to launch."
                    )
                }
            ),
            400,
        )

    if not preserve_imported_config:
        config = sanitize_config_for_operation_template(
            config,
            use_case,
            framework,
            preserve_dataset_fields=bool(
                metadata.get("preserve_dataset_fields")
            ),
        )
    config = normalize_dataset_class_metadata(config)
    yaml_text = dump_yaml(config)
    filename = build_download_filename(
        use_case,
        framework,
        config,
        metadata,
    )

    existing_run = find_matching_running_run(use_case, yaml_text)
    if existing_run is not None:
        run_id = str(existing_run.get("run_id") or "")
        normalized_framework = normalize_catalog_framework(framework)
        existing_run["framework"] = normalized_framework
        active_run = EXPERIMENT_RUNS.get(run_id)
        if active_run is not None:
            active_run["framework"] = normalized_framework
        stored_metadata = load_run_metadata(run_id) or {}
        stored_metadata["framework"] = normalized_framework
        write_run_metadata(run_id, stored_metadata)
        print_experiment_page_url(run_id)
        return jsonify(
            {
                "runId": run_id,
                "runUrl": f"/st-edge-ai-model-configurator/runs/{run_id}",
                "message": "Experiment is already running. Reopening it.",
                "reusedRun": True,
            }
        )

    developer_cloud_credentials = get_request_developer_cloud_credentials(
        payload
    )
    has_environment_credentials = bool(
        os.environ.get("stmai_username")
        and os.environ.get("stmai_password")
    )
    if (
        requires_developer_cloud_credentials(config)
        and not has_environment_credentials
        and developer_cloud_credentials is None
    ):
        return (
            jsonify(
                {
                    "credentialsRequired": True,
                    "error": (
                        "Model Bench credentials are "
                        "required to launch this experiment."
                    ),
                }
            ),
            428,
        )

    try:
        stop_running_runs_for_use_case(use_case)
        run_id, _ = launch_experiment_run(
            use_case,
            framework,
            yaml_text,
            filename,
            developer_cloud_credentials=developer_cloud_credentials,
        )
        print_experiment_page_url(run_id)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409
    except OSError as exc:
        return (
            jsonify(
                {"error": f"Unable to launch the experiment: {exc}"}
            ),
            500,
        )

    return jsonify(
        {
            "runId": run_id,
            "runUrl": f"/st-edge-ai-model-configurator/runs/{run_id}",
            "message": "Experiment launched in a new tab.",
            "reusedRun": False,
        }
    )


@app.server.get("/st-edge-ai-model-configurator/runs/<run_id>")
def show_react_run_page(run_id: str):
    del run_id
    return show_react_frontend()


@app.server.get("/runs/<run_id>")
def redirect_legacy_run_page(run_id: str):
    return redirect(f"/st-edge-ai-model-configurator/runs/{run_id}")


@app.server.get("/st-edge-ai-model-configurator/")
def show_react_frontend():
    if not REACT_FRONTEND_DIST_DIR.exists():
        return jsonify(
            {
                "error": (
                    "React frontend build not found. Run `npm install` and "
                    "`npm run build` in common/config_generator/"
                    "yaml-generator-ui first."
                )
            }
        ), 404

    return send_from_directory(REACT_FRONTEND_DIST_DIR, "index.html")


@app.server.get("/st-edge-ai-model-configurator/<path:asset_path>")
def show_react_frontend_asset(asset_path: str):
    if not REACT_FRONTEND_DIST_DIR.exists():
        return jsonify(
            {
                "error": (
                    "React frontend build not found. Run `npm install` and "
                    "`npm run build` in common/config_generator/"
                    "yaml-generator-ui first."
                )
            }
        ), 404

    requested_path = (REACT_FRONTEND_DIST_DIR / asset_path).resolve()
    try:
        requested_path.relative_to(REACT_FRONTEND_DIST_DIR.resolve())
    except ValueError:
        abort(404)

    if requested_path.exists() and requested_path.is_file():
        return send_from_directory(REACT_FRONTEND_DIST_DIR, asset_path)

    return send_from_directory(REACT_FRONTEND_DIST_DIR, "index.html")


RUN_STATUS_CLASSNAMES = {
    "running": "status-banner status-info reveal",
    "success": "status-banner status-success reveal",
    "failed": "status-banner status-error reveal",
}


RUN_BOX_STYLE = {
    "margin": "0",
    "padding": "16px",
    "borderRadius": "16px",
    "background": "#0F1720",
    "color": "#E2E8F0",
    "height": "100%",
    "minHeight": "0",
    "overflow": "auto",
    "whiteSpace": "pre-wrap",
    "wordBreak": "break-word",
    "fontFamily": "Consolas, Monaco, monospace",
    "fontSize": "13px",
    "lineHeight": "1.45",
    "boxSizing": "border-box",
}


RUN_PANEL_STYLE = {
    **CARD_STYLE,
    "height": "520px",
    "display": "flex",
    "flexDirection": "column",
}


def extract_run_id_from_path(pathname: str | None) -> str | None:
    if not pathname:
        return None

    match = re.fullmatch(
        r"/(?:st-edge-ai-model-configurator/)?runs/([^/]+)",
        pathname,
    )
    if not match:
        return None
    return match.group(1)


def build_key_value_block(label: str, value: Any) -> html.Div:
    return html.Div(
        [
            html.Div(
                label,
                style={
                    "fontSize": "12px",
                    "textTransform": "uppercase",
                    "letterSpacing": "0.06em",
                    "color": "#7A8592",
                    "marginBottom": "4px",
                },
            ),
            html.Div(
                str(value or "Unknown"),
                style={
                    "color": "#03234B",
                    "fontWeight": "600",
                    "wordBreak": "break-word",
                },
            ),
        ],
        style={"marginBottom": "12px"},
    )


def summarize_path(value: Any) -> str:
    if not value:
        return "Unknown"

    raw_text = str(value)
    try:
        path = Path(raw_text)
    except (TypeError, ValueError):
        return raw_text

    name = path.name or raw_text
    parent_name = path.parent.name if path.parent.name else ""
    if parent_name:
        return f"{parent_name}/{name}"
    return name


def build_compact_meta_card(label: str, value: Any) -> html.Div:
    return html.Div(
        [
            html.Div(
                label,
                style={
                    "fontSize": "11px",
                    "textTransform": "uppercase",
                    "letterSpacing": "0.08em",
                    "color": "#7A8592",
                    "marginBottom": "6px",
                },
            ),
            html.Div(
                str(value or "Unknown"),
                style={
                    "fontSize": "14px",
                    "fontWeight": "700",
                    "color": "#03234B",
                    "whiteSpace": "normal",
                    "overflowWrap": "anywhere",
                    "lineHeight": "1.35",
                },
            ),
        ],
        style={
            "padding": "14px 16px",
            "borderRadius": "14px",
            "background": "#F8FAFC",
            "border": "1px solid rgba(166, 173, 181, 0.28)",
            "boxShadow": "0 8px 20px rgba(3, 35, 75, 0.04)",
        },
    )


def build_run_meta_children(run_payload: dict[str, Any]) -> html.Div:
    status_value = str(run_payload.get("status") or "running").capitalize()
    created_at = str(run_payload.get("created_at") or "")
    launched_at = created_at.replace("T", " ").replace("+00:00", " UTC")
    if not launched_at:
        launched_at = "Unknown"

    technical_rows = [
        ("Entry script", run_payload.get("script_path")),
        ("YAML path", run_payload.get("yaml_path")),
        ("Working directory", run_payload.get("working_directory")),
        ("Command", run_payload.get("command_text")),
    ]

    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        build_compact_meta_card(
                            "Use case",
                            run_payload.get("use_case"),
                        ),
                        style={"gridColumn": "1 / -1"},
                    ),
                    build_compact_meta_card(
                        "Run status",
                        status_value,
                    ),
                    build_compact_meta_card(
                        "Launched at",
                        launched_at,
                    ),
                    build_compact_meta_card(
                        "Configuration",
                        summarize_path(run_payload.get("yaml_path")),
                    ),
                    build_compact_meta_card(
                        "Runner",
                        summarize_path(run_payload.get("script_path")),
                    ),
                ],
                style={
                    "display": "grid",
                    "gridTemplateColumns": "repeat(2, minmax(0, 1fr))",
                    "gap": "14px",
                    "alignContent": "start",
                },
            ),
            html.Details(
                [
                    html.Summary(
                        "Advanced technical details",
                        style={
                            "cursor": "pointer",
                            "fontWeight": "600",
                            "color": "#03234B",
                        },
                    ),
                    html.Div(
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Div(
                                            label,
                                            style={
                                                "fontSize": "11px",
                                                "textTransform": "uppercase",
                                                "letterSpacing": "0.08em",
                                                "color": "#7A8592",
                                                "marginBottom": "6px",
                                            },
                                        ),
                                        html.Pre(
                                            str(value or "Unknown"),
                                            style={
                                                "margin": "0",
                                                "padding": "12px 14px",
                                                "borderRadius": "12px",
                                                "background": "#F8FAFC",
                                                "border": (
                                                    "1px solid rgba(166, 173, "
                                                    "181, 0.28)"
                                                ),
                                                "color": "#03234B",
                                                "whiteSpace": "pre-wrap",
                                                "wordBreak": "break-word",
                                                "fontSize": "12px",
                                                "fontFamily": (
                                                    "Consolas, Monaco, "
                                                    "monospace"
                                                ),
                                                "lineHeight": "1.45",
                                            },
                                        ),
                                    ]
                                )
                                for label, value in technical_rows
                            ],
                            style={
                                "display": "grid",
                                "gridTemplateColumns": (
                                    "repeat(2, minmax(0, 1fr))"
                                ),
                                "gap": "14px",
                            },
                        ),
                        style={"marginTop": "10px"},
                    ),
                ],
                open=False,
                style={
                    "padding": "12px 14px",
                    "borderRadius": "14px",
                    "background": "#FFFFFF",
                    "border": "1px solid rgba(166, 173, 181, 0.28)",
                    "height": "fit-content",
                },
            ),
        ],
        style={
            "display": "grid",
            "gridTemplateColumns": (
                "minmax(320px, 0.9fr) minmax(420px, 1.1fr)"
            ),
            "gap": "18px",
            "alignItems": "start",
        },
    )


def build_hardware_section(
    title: str,
    children: list[Any],
    description: str | None = None,
) -> html.Div:
    header_children: list[Any] = [
        html.Div(
            title,
            style={
                "fontSize": "13px",
                "fontWeight": "700",
                "textTransform": "uppercase",
                "letterSpacing": "0.08em",
                "color": "#8EA0B5",
            },
        )
    ]
    if description:
        header_children.append(
            html.Div(
                description,
                style={
                    "fontSize": "13px",
                    "color": "#9FB0C3",
                    "marginTop": "6px",
                },
            )
        )

    return html.Div(
        [
            html.Div(header_children, style={"marginBottom": "14px"}),
            *children,
        ],
        style={
            "padding": "18px",
            "borderRadius": "18px",
            "background": "#FFFFFF",
            "border": "1px solid rgba(166, 173, 181, 0.38)",
            "boxShadow": "0 14px 30px rgba(3, 35, 75, 0.06)",
            "height": "100%",
        },
    )


def build_info_grid_item(label: str, value: Any) -> html.Div:
    return html.Div(
        [
            html.Div(
                label,
                style={
                    "fontSize": "11px",
                    "textTransform": "uppercase",
                    "letterSpacing": "0.08em",
                    "color": "#7A8592",
                    "marginBottom": "6px",
                },
            ),
            html.Div(
                str(value or "Unknown"),
                style={
                    "fontSize": "14px",
                    "fontWeight": "600",
                    "color": "#03234B",
                    "wordBreak": "normal",
                    "overflowWrap": "normal",
                },
            ),
        ],
        style={
            "padding": "14px 16px",
            "borderRadius": "14px",
            "background": "#F8FAFC",
            "border": "1px solid rgba(166, 173, 181, 0.28)",
        },
    )


def build_host_grid_item(label: str, value: Any) -> html.Div:
    return html.Div(
        [
            html.Div(
                label,
                style={
                    "fontSize": "11px",
                    "textTransform": "uppercase",
                    "letterSpacing": "0.08em",
                    "color": "#7A8592",
                    "marginBottom": "6px",
                },
            ),
            html.Div(
                str(value or "Unknown"),
                style={
                    "fontSize": "14px",
                    "fontWeight": "600",
                    "color": "#03234B",
                    "whiteSpace": "normal",
                    "overflowWrap": "anywhere",
                    "wordBreak": "break-word",
                    "lineHeight": "1.35",
                },
            ),
        ],
        style={
            "padding": "14px 16px",
            "borderRadius": "14px",
            "background": "#F8FAFC",
            "border": "1px solid rgba(166, 173, 181, 0.28)",
            "minWidth": "0",
        },
    )


def build_run_hardware_children(
    hardware_info: dict[str, Any] | None,
    live_snapshot: dict[str, Any] | None,
    history: dict[str, Any] | None,
) -> list[Any]:
    hardware_info = hardware_info or {}
    live_snapshot = live_snapshot or get_live_hardware_snapshot(hardware_info)
    history = history or {
        "timestamps": [],
        "cpu": [],
        "ram": [],
        "gpu_util": {},
        "gpu_mem": {},
    }
    palette = ["#3CB4E6", "#FFD200", "#F97316", "#22C55E"]
    ram_total_text = live_snapshot.get("ram_total_live") or live_snapshot.get(
        "ram_total",
        "Unknown",
    )

    tiles = [
        build_monitor_tile(
            "CPU",
            (
                f"{live_snapshot['cpu_percent']:.1f}%"
                if live_snapshot.get("cpu_percent") is not None
                else "N/A"
            ),
            f"{live_snapshot.get('cpu_cores', 0)} logical cores",
            live_snapshot.get("cpu_percent"),
            "#3CB4E6",
        ),
        build_monitor_tile(
            "RAM",
            (
                f"{live_snapshot['ram_percent']:.1f}%"
                if live_snapshot.get("ram_percent") is not None
                else "N/A"
            ),
            f"{live_snapshot.get('ram_used', 'Unknown')} / {ram_total_text}",
            live_snapshot.get("ram_percent"),
            "#FFD200",
        ),
    ]

    gpu_cards: list[Any] = []
    gpu_util_series: list[dict[str, Any]] = []
    gpu_mem_series: list[dict[str, Any]] = []
    gpu_metrics = live_snapshot.get("gpus") or []
    for index, gpu in enumerate(gpu_metrics):
        accent = palette[(index + 2) % len(palette)]
        util_percent = gpu.get("util_percent")
        mem_percent = gpu.get("memory_percent")
        tiles.append(
            build_monitor_tile(
                str(gpu.get("label") or f"GPU {index}"),
                (
                    f"{util_percent:.1f}%"
                    if util_percent is not None
                    else "N/A"
                ),
                (
                    f"{gpu.get('name', 'Unknown')} | "
                    f"MEM {mem_percent:.1f}%"
                    if mem_percent is not None
                    else f"{gpu.get('name', 'Unknown')} | MEM N/A"
                ),
                util_percent,
                accent,
            )
        )
        gpu_cards.append(
            html.Div(
                [
                    html.Div(
                        str(gpu.get("label") or f"GPU {index}"),
                        style={
                            "fontWeight": "700",
                            "color": "#E2E8F0",
                            "marginBottom": "4px",
                        },
                    ),
                    html.Div(
                        str(gpu.get("name") or "Unknown"),
                        style={"color": "#9FB0C3", "fontSize": "13px"},
                    ),
                    html.Div(
                        (
                            f"Utilization: {util_percent:.1f}% | "
                            f"Memory: {gpu.get('memory_used_mb', 0):.0f} / "
                            f"{gpu.get('memory_total_mb', 0):.0f} MB"
                            if util_percent is not None
                            and gpu.get("memory_used_mb") is not None
                            and gpu.get("memory_total_mb") is not None
                            else "Live GPU metrics unavailable"
                        ),
                        style={
                            "color": "#CBD5E1",
                            "fontSize": "13px",
                            "marginTop": "8px",
                        },
                    ),
                    html.Div(
                        (
                            f"Temperature: {gpu.get('temperature_c', 0):.0f} C"
                            if gpu.get("temperature_c") is not None
                            else "Temperature: N/A"
                        ),
                        style={
                            "color": accent,
                            "fontSize": "12px",
                            "marginTop": "6px",
                        },
                    ),
                ],
                style={
                    "padding": "14px 16px",
                    "borderRadius": "16px",
                    "background": "#F8FAFC",
                    "border": "1px solid rgba(166, 173, 181, 0.38)",
                    "boxShadow": "0 10px 22px rgba(3, 35, 75, 0.05)",
                },
            )
        )
        gpu_util_series.append(
            {
                "name": f"{gpu.get('label', f'GPU {index}')} util",
                "values": history.get("gpu_util", {}).get(
                    str(gpu.get("label") or f"GPU {index}"),
                    [],
                ),
                "color": accent,
            }
        )
        gpu_mem_series.append(
            {
                "name": f"{gpu.get('label', f'GPU {index}')} mem",
                "values": history.get("gpu_mem", {}).get(
                    str(gpu.get("label") or f"GPU {index}"),
                    [],
                ),
                "color": accent,
            }
        )

    host_card = build_host_grid_item("Host", hardware_info.get("hostname"))
    os_card = build_info_grid_item(
        "Operating system",
        hardware_info.get("os"),
    )
    ram_card = build_info_grid_item(
        "Installed RAM",
        live_snapshot.get("ram_total_live") or hardware_info.get("ram"),
    )

    overview_section = build_hardware_section(
        "Current load",
        [
            html.Div(
                tiles,
                style={
                    "display": "grid",
                    "gridTemplateColumns": "repeat(3, minmax(0, 1fr))",
                    "gap": "14px",
                },
            )
        ],
    )

    system_section = build_hardware_section(
        "System details",
        [
            html.Div(
                [
                    html.Div(
                        host_card,
                        style={"gridColumn": "1 / -1", "minWidth": "0"},
                    ),
                    html.Div(os_card, style={"minWidth": "0"}),
                    html.Div(ram_card, style={"minWidth": "0"}),
                ],
                style={
                    "display": "grid",
                    "gridTemplateColumns": "repeat(2, minmax(0, 1fr))",
                    "gap": "10px 16px",
                },
            )
        ],
    )

    history_section = build_hardware_section(
        "History",
        [
            html.Div(
                [
                    dcc.Graph(
                        figure=build_monitor_figure(
                            "CPU and RAM history",
                            history.get("timestamps", []),
                            [
                                {
                                    "name": "CPU",
                                    "values": history.get("cpu", []),
                                    "color": "#3CB4E6",
                                },
                                {
                                    "name": "RAM",
                                    "values": history.get("ram", []),
                                    "color": "#FFD200",
                                },
                            ],
                        ),
                        config={"displayModeBar": False, "responsive": True},
                        style={
                            "height": "280px",
                            "borderRadius": "18px",
                            "overflow": "hidden",
                            "background": "#FFFFFF",
                        },
                    ),
                    dcc.Graph(
                        figure=build_monitor_figure(
                            "GPU history",
                            history.get("timestamps", []),
                            gpu_util_series or gpu_mem_series,
                        ),
                        config={"displayModeBar": False, "responsive": True},
                        style={
                            "height": "280px",
                            "borderRadius": "18px",
                            "overflow": "hidden",
                            "background": "#FFFFFF",
                        },
                    ),
                ],
                style={
                    "display": "grid",
                    "gridTemplateColumns": (
                        "repeat(auto-fit, minmax(320px, 1fr))"
                    ),
                    "gap": "14px",
                },
            )
        ],
    )

    live_section = build_hardware_section(
        "Live monitor",
        [build_terminal_monitor(live_snapshot)],
    )

    gpu_section = build_hardware_section(
        "GPU details",
        [
            html.Div(
                gpu_cards
                or [
                    html.Div(
                        (
                            "No live NVIDIA GPU metrics detected. CPU and "
                            "RAM history remain available."
                        ),
                        style={
                            "padding": "16px",
                            "borderRadius": "16px",
                            "background": "#F8FAFC",
                            "border": (
                                "1px solid rgba(166, 173, 181, 0.38)"
                            ),
                            "color": "#525A63",
                        },
                    )
                ],
                style={
                    "display": "grid",
                    "gridTemplateColumns": (
                        "repeat(auto-fit, minmax(260px, 1fr))"
                    ),
                    "gap": "14px",
                },
            )
        ],
    )

    return [
        html.Div(
            [
                html.Div(
                    system_section,
                    style={"gridArea": "system"},
                ),
                html.Div(
                    gpu_section,
                    style={"gridArea": "gpu"},
                ),
                html.Div(
                    live_section,
                    style={"gridArea": "live"},
                ),
                html.Div(
                    overview_section,
                    style={"gridArea": "current"},
                ),
                html.Div(
                    history_section,
                    style={"gridArea": "history", "height": "100%"},
                ),
            ],
            style={
                "display": "grid",
                "gridTemplateColumns": (
                    "minmax(480px, 1.15fr) minmax(280px, 0.8fr) "
                    "minmax(420px, 1.1fr)"
                ),
                "gridTemplateAreas": (
                    '"system gpu history" '
                    '"live current history"'
                ),
                "gap": "18px",
                "alignItems": "stretch",
            },
        )
    ]


def build_run_metric_figure(
    series: list[dict[str, Any]],
) -> dict[str, Any]:
    palette = ["#3CB4E6", "#FFD200", "#F97316", "#22C55E", "#64748B"]
    return {
        "data": [
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": str(item.get("label") or "Metric"),
                "x": [point.get("x") for point in item.get("points", [])],
                "y": [point.get("y") for point in item.get("points", [])],
                "line": {
                    "color": palette[index % len(palette)],
                    "width": 2.5,
                    "shape": "spline",
                    "smoothing": 0.5,
                },
                "marker": {"size": 5},
                "hovertemplate": "%{y:.4g}<extra>%{fullData.name}</extra>",
            }
            for index, item in enumerate(series[:6])
            if item.get("points")
        ],
        "layout": {
            "margin": {"l": 46, "r": 18, "t": 18, "b": 36},
            "paper_bgcolor": "#FFFFFF",
            "plot_bgcolor": "#F8FAFC",
            "font": {"color": "#03234B", "size": 11},
            "hovermode": "x unified",
            "legend": {
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "left",
                "x": 0,
                "font": {"size": 10, "color": "#525A63"},
            },
            "xaxis": {
                "showgrid": False,
                "showline": True,
                "linecolor": "rgba(166, 173, 181, 0.6)",
                "tickfont": {"size": 10, "color": "#667085"},
            },
            "yaxis": {
                "showgrid": True,
                "gridcolor": "rgba(166, 173, 181, 0.18)",
                "zeroline": False,
                "tickfont": {"size": 10, "color": "#667085"},
            },
        },
    }


def build_run_metric_tiles(metrics: list[dict[str, Any]]) -> html.Div:
    if not metrics:
        return html.Div(
            "No training metrics detected yet.",
            style={
                "padding": "12px 14px",
                "borderRadius": "14px",
                "background": "#F8FAFC",
                "color": "#525A63",
                "border": "1px solid rgba(166, 173, 181, 0.28)",
            },
        )

    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        str(item.get("label") or "Metric"),
                        style={
                            "fontSize": "11px",
                            "textTransform": "uppercase",
                            "letterSpacing": "0.06em",
                            "color": "#7A8592",
                        },
                    ),
                    html.Div(
                        str(item.get("value") or "N/A"),
                        style={
                            "fontSize": "18px",
                            "fontWeight": "800",
                            "color": "#03234B",
                            "marginTop": "4px",
                        },
                    ),
                ],
                style={
                    "padding": "12px 14px",
                    "borderRadius": "14px",
                    "background": "#F8FAFC",
                    "border": "1px solid rgba(166, 173, 181, 0.28)",
                },
            )
            for item in metrics[:6]
        ],
        style={
            "display": "grid",
            "gridTemplateColumns": "repeat(2, minmax(0, 1fr))",
            "gap": "10px",
        },
    )


def build_run_output_list(
    run_id: str,
    artifacts: list[dict[str, Any]],
    dashboards: list[dict[str, Any]],
) -> html.Div:
    visible_artifacts = artifacts[:12]
    if not visible_artifacts and not dashboards:
        return html.Div(
            "No outputs detected yet.",
            style={
                "padding": "12px 14px",
                "borderRadius": "14px",
                "background": "#F8FAFC",
                "color": "#525A63",
                "border": "1px solid rgba(166, 173, 181, 0.28)",
            },
        )

    dashboard_items = [
        html.Div(
            [
                html.Div(
                    str(item.get("label") or "Dashboard"),
                    style={"fontWeight": "700", "color": "#03234B"},
                ),
                html.Div(
                    str(item.get("path") or ""),
                    style={
                        "fontSize": "12px",
                        "color": "#525A63",
                        "overflowWrap": "anywhere",
                    },
                ),
            ],
            style={
                "padding": "10px 12px",
                "borderRadius": "12px",
                "background": "#FFF8D8",
                "border": "1px solid rgba(255, 210, 0, 0.5)",
            },
        )
        for item in dashboards
    ]

    artifact_items = []
    for item in visible_artifacts:
        artifact_path = str(item.get("path") or "")
        href = (
            f"/api/runs/{run_id}/artifact-file?path="
            f"{quote(artifact_path, safe='')}"
        )
        artifact_items.append(
            html.A(
                [
                    html.Div(
                        str(item.get("label") or "Output"),
                        style={"fontWeight": "700", "color": "#03234B"},
                    ),
                    html.Div(
                        f"{item.get('type', 'file')} | "
                        f"{item.get('relativePath', '')}",
                        style={
                            "fontSize": "12px",
                            "color": "#525A63",
                            "overflowWrap": "anywhere",
                        },
                    ),
                ],
                href=href,
                target="_blank",
                style={
                    "display": "block",
                    "padding": "10px 12px",
                    "borderRadius": "12px",
                    "background": "#F8FAFC",
                    "border": "1px solid rgba(166, 173, 181, 0.28)",
                    "textDecoration": "none",
                },
            )
        )

    return html.Div(
        [*dashboard_items, *artifact_items],
        style={
            "display": "flex",
            "flexDirection": "column",
            "gap": "8px",
            "maxHeight": "220px",
            "overflow": "auto",
        },
    )


def build_run_observability_children(
    run_id: str,
    log_text: Any,
    artifact_payload: dict[str, Any] | None,
) -> html.Div:
    artifact_payload = artifact_payload or {}
    metrics = artifact_payload.get("metrics") or []
    series = artifact_payload.get("series") or []
    artifacts = artifact_payload.get("artifacts") or []
    dashboards = artifact_payload.get("dashboards") or []

    return html.Div(
        [
            html.Div(
                [
                    html.H3("Logs", style={"marginTop": "0"}),
                    html.Pre(
                        log_text or "No logs yet.",
                        style={**RUN_BOX_STYLE, "flex": "1 1 auto"},
                    ),
                ],
                style={
                    "height": "520px",
                    "display": "flex",
                    "flexDirection": "column",
                    "minWidth": "0",
                },
            ),
            html.Div(
                [
                    html.H3("Metrics", style={"marginTop": "0"}),
                    build_run_metric_tiles(metrics),
                    (
                        dcc.Graph(
                            figure=build_run_metric_figure(series),
                            config={
                                "displayModeBar": False,
                                "responsive": True,
                            },
                            style={
                                "height": "260px",
                                "marginTop": "12px",
                                "borderRadius": "16px",
                                "overflow": "hidden",
                                "background": "#FFFFFF",
                            },
                        )
                        if series
                        else html.Div()
                    ),
                    html.H3("Outputs", style={"marginTop": "16px"}),
                    build_run_output_list(run_id, artifacts, dashboards),
                ],
                style={
                    "height": "520px",
                    "display": "flex",
                    "flexDirection": "column",
                    "minWidth": "0",
                    "overflow": "auto",
                },
            ),
        ],
        style={
            "display": "grid",
            "gridTemplateColumns": "repeat(auto-fit, minmax(320px, 1fr))",
            "gap": "18px",
            "alignItems": "stretch",
        },
    )


def build_editor_layout() -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                "STM32AI Yaml Generator",
                                className="hero-eyebrow",
                            ),
                            html.H1(
                                "OPTIMIZE AND EDIT YOUR YAML CONFIGURATION",
                                className="hero-title",
                            ),
                            html.P(
                                "Load a YAML, or adjust it through the guided "
                                "editor, then export the final configuration.",
                                className="hero-subtitle",
                            ),
                        ],
                        className="hero-copy",
                    ),
                ],
                className="hero-banner",
            ),
            build_selector_card(),
            html.Div(
                [
                    html.Div(
                        [
                            dcc.Upload(
                                id="upload-yaml",
                                children=html.Div(
                                    "Load Yaml ",
                                    className="primary-btn",
                                    style=BUTTON_STYLE,
                                ),
                                multiple=False,
                                className="upload-shell",
                            ),
                            html.Button(
                                "Save Yaml ",
                                id="save-yaml-button",
                                n_clicks=0,
                                className="primary-btn",
                                style=BUTTON_STYLE,
                            ),
                            html.Button(
                                "Launch experiment",
                                id="launch-experiment-button",
                                n_clicks=0,
                                className="secondary-btn",
                                style=SECONDARY_BUTTON_STYLE,
                            ),
                        ],
                        className="action-row",
                        style={
                            "display": "flex",
                            "gap": "12px",
                            "flexWrap": "wrap",
                            "alignItems": "center",
                            "justifyContent": "flex-end",
                        },
                    ),
                    html.Div(
                        id="source-status",
                        className="status-slot",
                        style={"marginTop": "14px"},
                    ),
                    html.Div(
                        id="form-status",
                        className="status-slot",
                        style={"marginTop": "10px"},
                    ),
                    html.Div(
                        id="save-status",
                        className="status-slot",
                        style={"marginTop": "10px"},
                    ),
                    html.Div(
                        id="save-client-status",
                        className="status-slot",
                        style={"marginTop": "10px"},
                    ),
                    html.Div(
                        id="launch-status",
                        className="status-slot",
                        style={"marginTop": "10px"},
                    ),
                    dcc.Download(id="yaml-download"),
                ],
                className="action-strip reveal",
                style={"marginTop": "18px"},
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.H3(
                                "YAML Fields",
                                className="yaml-card-title",
                                style={"marginTop": "0"},
                            ),
                            html.Div(
                                id="config-form",
                                className="yaml-form-grid",
                            ),
                        ],
                        className="yaml-card reveal",
                        style={
                            **CARD_STYLE,
                            "width": "100%",
                            "paddingBottom": "32px",
                        },
                    ),
                ],
                className="yaml-panel",
                style={"marginTop": "18px"},
            ),
        ],
        className="app-shell",
        style=PAGE_STYLE,
    )


def build_run_layout(run_id: str) -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    dcc.Link(
                        "Back to YAML editor",
                        href="/",
                        style={
                            "color": "#03234B",
                            "fontWeight": "600",
                            "textDecoration": "none",
                        },
                    ),
                    html.Div(
                        "Execution Monitor",
                        className="hero-eyebrow",
                        style={"marginTop": "18px"},
                    ),
                    html.H1(
                        f"Run {run_id}",
                        className="hero-title",
                    ),
                    html.P(
                        "Live execution logs, metrics, outputs, launched "
                        "YAML, and detected host hardware.",
                        className="hero-subtitle",
                    ),
                    html.Div(
                        id="run-page-status",
                        className="status-banner status-info reveal",
                        style={
                            "padding": "10px 12px",
                            "borderRadius": "14px",
                            "display": "inline-block",
                            "marginTop": "10px",
                        },
                    ),
                ],
                className="hero-banner",
            ),
            html.Div(
                [
                    html.Details(
                        [
                            html.Summary(
                                html.Span(
                                    "Experiment details",
                                    className="yaml-section-title",
                                ),
                                className="yaml-section-summary",
                            ),
                            html.Div(
                                id="run-page-meta",
                                className="yaml-section-body",
                                style={"marginTop": "14px"},
                            ),
                        ],
                        open=False,
                        className="yaml-section reveal",
                        style={
                            **CARD_STYLE,
                            "marginTop": "18px",
                        },
                    ),
                    html.Details(
                        [
                            html.Summary(
                                html.Span(
                                    "Host hardware",
                                    className="yaml-section-title",
                                ),
                                className="yaml-section-summary",
                            ),
                            html.Div(
                                html.Div(
                                    id="run-page-hardware",
                                    style={"width": "100%"},
                                ),
                                className="yaml-section-body",
                                style={"marginTop": "14px"},
                            ),
                        ],
                        open=False,
                        className="yaml-section reveal",
                        style={
                            **CARD_STYLE,
                            "marginTop": "18px",
                        },
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.H3(
                                        "Logs, metrics and outputs",
                                        style={"marginTop": "0"},
                                    ),
                                    html.P(
                                        "Standard output, training metrics, "
                                        "and detected outputs update during "
                                        "the run.",
                                        style={
                                            "color": "#525A63",
                                            "marginTop": "0",
                                        },
                                    ),
                                    html.Div(id="run-page-observability"),
                                ],
                                style={**CARD_STYLE, "minWidth": "0"},
                            ),
                            html.Div(
                                [
                                    html.H3(
                                        "YAML used for this run",
                                        style={"marginTop": "0"},
                                    ),
                                    html.P(
                                        "Exact configuration generated from "
                                        "the user selection and edits before "
                                        "launch.",
                                        style={
                                            "color": "#525A63",
                                            "marginTop": "0",
                                        },
                                    ),
                                    html.Pre(
                                        id="run-page-yaml",
                                        style={
                                            **RUN_BOX_STYLE,
                                            "flex": "1 1 auto",
                                        },
                                    ),
                                ],
                                style=RUN_PANEL_STYLE,
                            ),
                        ],
                        style={
                            "display": "grid",
                            "gridTemplateColumns": (
                                "repeat(auto-fit, minmax(360px, 1fr))"
                            ),
                            "gap": "18px",
                            "marginTop": "18px",
                            "alignItems": "stretch",
                        },
                    ),
                ]
            ),
        ],
        className="app-shell",
        style=PAGE_STYLE,
    )


app.layout = html.Div(
    [
        dcc.Location(id="app-location", refresh=False),
        dcc.Interval(
            id="run-refresh-interval",
            interval=2000,
            n_intervals=0,
            disabled=True,
        ),
        dcc.Store(id="config-store"),
        dcc.Store(id="config-metadata-store"),
        dcc.Store(id="operation-mode-options-store"),
        dcc.Store(id="framework-options-store"),
        dcc.Store(id="selected-framework-store"),
        dcc.Store(id="augmentation-catalog-store"),
        dcc.Store(id="input-shape-custom-mode-store", data=False),
        dcc.Store(id="preset-field-paths-store", data=[]),
        dcc.Store(
            id="launch-run-url",
            data={"status": "idle", "url": ""},
        ),
        dcc.Store(id="launch-window-primer", data=0),
        dcc.Input(
            id="augmentation-order-input",
            type="text",
            value="",
            style={"display": "none"},
        ),
        dcc.Input(
            id="save-request-id",
            type="text",
            value="",
            style={"display": "none"},
        ),
        dcc.Input(
            id="save-payload-filename",
            type="text",
            value="",
            style={"display": "none"},
        ),
        dcc.Textarea(
            id="save-payload-text",
            value="",
            style={"display": "none"},
        ),
        html.Div(id="launch-run-trigger", style={"display": "none"}),
        html.Div(id="page-content"),
    ]
)


@app.callback(
    Output("page-content", "children"),
    Output("run-refresh-interval", "disabled"),
    Input("app-location", "pathname"),
)
def render_page_from_path(
    pathname: str | None,
) -> tuple[html.Div, bool]:
    run_id = extract_run_id_from_path(pathname)
    if run_id:
        return build_run_layout(run_id), False
    return build_editor_layout(), True


@app.callback(
    Output("run-page-status", "children"),
    Output("run-page-status", "className"),
    Output("run-page-meta", "children"),
    Output("run-page-observability", "children"),
    Output("run-page-yaml", "children"),
    Output("run-page-hardware", "children"),
    Input("run-refresh-interval", "n_intervals"),
    Input("app-location", "pathname"),
    prevent_initial_call=False,
)
def refresh_run_page_content(
    n_intervals: int,
    pathname: str | None,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    del n_intervals

    run_id = extract_run_id_from_path(pathname)
    if not run_id:
        return no_update, no_update, no_update, no_update, no_update, no_update

    run_payload = refresh_experiment_run(run_id)
    if run_payload is None:
        return (
            "Run not found",
            RUN_STATUS_CLASSNAMES["failed"],
            build_key_value_block("Run id", run_id),
            build_run_observability_children(
                run_id,
                "The requested run could not be found.",
                None,
            ),
            "No YAML available.",
            build_run_hardware_children(None, None, None),
        )

    status = str(run_payload.get("status", "running"))
    status_classname = RUN_STATUS_CLASSNAMES.get(
        status,
        RUN_STATUS_CLASSNAMES["running"],
    )
    live_snapshot = get_live_hardware_snapshot(
        run_payload.get("hardware_info")
    )
    history = append_hardware_history(run_id, live_snapshot)
    meta_children = build_run_meta_children(run_payload)
    artifact_payload = build_run_artifact_payload(run_id)
    return (
        f"Status: {status}",
        status_classname,
        meta_children,
        build_run_observability_children(
            run_id,
            run_payload.get("log") or "No logs yet.",
            artifact_payload,
        ),
        run_payload.get("yaml_text") or "No YAML available.",
        build_run_hardware_children(
            run_payload.get("hardware_info"),
            live_snapshot,
            history,
        ),
    )


app.clientside_callback(
    """
    function(n_clicks) {
        const launchWindowName = 'modelzoo-execution-window';

        if (!n_clicks) {
            return window.dash_clientside.no_update;
        }

        if (
            window.modelZooLaunchWindow &&
            !window.modelZooLaunchWindow.closed
        ) {
            window.modelZooLaunchWindow.close();
        }

        window.modelZooLaunchWindow = window.open(
            'about:blank',
            launchWindowName
        );

        if (
            window.modelZooLaunchWindow &&
            !window.modelZooLaunchWindow.closed
        ) {
            window.modelZooLaunchWindow.opener = null;
            window.modelZooLaunchWindow.document.title =
                'Launching experiment';
            window.modelZooLaunchWindow.document.body.innerHTML =
                '<div style="font-family: Segoe UI, Arial, sans-serif; ' +
                'padding: 24px;">Launching experiment...</div>';
        }

        return n_clicks;
    }
    """,
    Output("launch-window-primer", "data"),
    Input("launch-experiment-button", "n_clicks"),
    prevent_initial_call=True,
)
def run() -> None:
    """Start the development server using environment-driven host and port settings."""

    host = os.environ.get("YAML_GENERATOR_HOST", "127.0.0.1")
    try:
        requested_port = int(os.environ.get("YAML_GENERATOR_PORT", "8050"))
    except ValueError:
        requested_port = 8050

    debug_enabled = os.environ.get("YAML_GENERATOR_DEBUG") == "1"
    if host in {"127.0.0.1", "localhost"}:
        debug_enabled = os.environ.get("YAML_GENERATOR_DEBUG", "1") == "1"

    strict_port = os.environ.get("YAML_GENERATOR_STRICT_PORT") == "1"
    if strict_port and not is_port_available(requested_port):
        raise SystemExit(
            f"Port {requested_port} is busy. Stop that process or set "
            "YAML_GENERATOR_PORT to another value."
        )

    app_port = (
        requested_port
        if strict_port
        else get_available_port(requested_port)
    )
    if app_port != requested_port:
        print(
            f"Port {requested_port} is busy. Starting YAML generator on "
            f"port {app_port} instead."
        )

    local_url = f"http://127.0.0.1:{app_port}"
    print(
        "Application URL: "
        f"{local_url}/st-edge-ai-model-configurator/"
    )
    if host == "0.0.0.0":
        lan_ip = get_lan_ip_address()
        if lan_ip:
            print(f"Network URL: http://{lan_ip}:{app_port}")

    app.run(
        debug=debug_enabled,
        host=host,
        use_reloader=False,
        port=app_port,
    )


if __name__ == "__main__":
    run()