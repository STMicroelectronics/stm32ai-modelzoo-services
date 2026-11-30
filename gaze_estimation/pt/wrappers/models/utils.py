# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urljoin, urlparse

import torch

from common.model_utils.torch_utils import _download_checkpoint
from common.utils.models_utils import get_model_key
from gaze_estimation.pt.wrappers.models.checkpoints import (
    CHECKPOINT_STORAGE_URL_GE,
    MODEL_CHECKPOINTS,
)


def _extract_state_dict(checkpoint):
    """Extract model weights."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)}")

    for key in (
        "state_dict", "model_state_dict", "model_state", "student_state_dict", "model",
    ):
        value = checkpoint.get(key)
        if isinstance(value, Mapping) and value:
            return value

    if checkpoint and (all(torch.is_tensor(value) for value in checkpoint.values()) or (
        all(isinstance(key, str) for key in checkpoint) and any("." in key for key in checkpoint)
    )):
        return checkpoint

    raise KeyError(
        "Could not find model weights in checkpoint; expected state_dict, "
        "model_state_dict, model_state, student_state_dict, model, "
        "or a raw state dictionary"
    )


def normalize_state_dict(state_dict):
    """Remove repeated DataParallel/model wrapper prefixes, preserving model keys."""
    if not isinstance(state_dict, Mapping):
        raise TypeError(f"Unsupported state dictionary type: {type(state_dict)}")

    normalized = {}
    prefixes = ("module.", "model.")
    for key, value in state_dict.items():
        if not isinstance(key, str):
            raise TypeError(f"State dictionary keys must be strings, got {type(key)}")
        normalized_key = key
        while normalized_key.startswith(prefixes):
            for prefix in prefixes:
                if normalized_key.startswith(prefix):
                    normalized_key = normalized_key[len(prefix):]
                    break
        if normalized_key in normalized:
            raise ValueError(f"Duplicate checkpoint key after normalization: {normalized_key}")
        normalized[normalized_key] = value
    return normalized


def _load_checkpoint_file(model, checkpoint_path):
    """Restore a complete gaze model, including its head, with strict matching."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = normalize_state_dict(_extract_state_dict(checkpoint))
    model_state = model.state_dict()
    expected_keys = set(model_state)
    loaded_keys = set(state_dict)
    missing = sorted(expected_keys - loaded_keys)
    unexpected = sorted(loaded_keys - expected_keys)
    shape_mismatches = sorted(
        key
        for key in expected_keys & loaded_keys
        if not torch.is_tensor(state_dict[key])
        or model_state[key].shape != state_dict[key].shape
    )
    if missing or unexpected or shape_mismatches:
        raise RuntimeError(
            f"Incompatible gaze checkpoint {checkpoint_path}: "
            f"missing={missing}, unexpected={unexpected}, "
            f"shape_mismatches={shape_mismatches}"
        )
    model.load_state_dict(state_dict, strict=True)
    return model


def _imagenet_backbone_state(model, state_dict):
    """Resolve the classification head and canonical MobileNet backbone keys."""
    if hasattr(model, "net") and hasattr(model.net, "classifier"):
        # GazeMobileNetV2 retains the ImageNet classifier in net but predicts
        # gaze through regressor. Neither head is part of initialization.
        backbone_state = {}
        for key, value in state_dict.items():
            if key.startswith(("net.classifier.", "classifier.")):
                continue
            if hasattr(model, "regressor") and key.startswith("regressor."):
                continue
            if key.startswith("net."):
                key = key[len("net."):]
            elif hasattr(model, "feature_extractor") and key.startswith("feature_extractor."):
                # These are aliases of net.features, not additional weights.
                key = "features." + key[len("feature_extractor."):]
            if key in backbone_state:
                previous = backbone_state[key]
                if not (
                    torch.is_tensor(previous)
                    and torch.is_tensor(value)
                    and torch.equal(previous, value)
                ):
                    raise RuntimeError(f"Conflicting ImageNet backbone aliases for {key}")
            backbone_state[key] = value
        return model.net, "classifier.", backbone_state

    if hasattr(model, "fc"):
        head_prefix = "fc."
    elif hasattr(model, "classifier"):
        head_prefix = "classifier."
    else:
        raise TypeError(
            f"No supported ImageNet classification head found on {type(model).__name__}"
        )
    backbone_state = {
        key: value for key, value in state_dict.items() if not key.startswith(head_prefix)
    }
    return model, head_prefix, backbone_state


def load_imagenet_backbone(model, checkpoint_path):
    """Load every backbone weight/buffer while retaining randomly initialized heads.

    Like the deployment factory, reject missing, unexpected or shape-mismatched
    backbone keys before modifying the model, even when the head shapes match.
    Return the original checkpoint, not a partially restored gaze model.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = normalize_state_dict(_extract_state_dict(checkpoint))
    backbone_model, head_prefix, backbone_state = _imagenet_backbone_state(model, state_dict)
    model_state = backbone_model.state_dict()
    expected_keys = {key for key in model_state if not key.startswith(head_prefix)}
    loaded_keys = set(backbone_state)
    missing = sorted(expected_keys - loaded_keys)
    unexpected = sorted(loaded_keys - expected_keys)
    shape_mismatches = sorted(
        key
        for key in expected_keys & loaded_keys
        if not torch.is_tensor(backbone_state[key])
        or model_state[key].shape != backbone_state[key].shape
    )
    if missing or unexpected or shape_mismatches:
        raise RuntimeError(
            f"Incompatible ImageNet backbone {checkpoint_path}: "
            f"missing={missing}, unexpected={unexpected}, "
            f"shape_mismatches={shape_mismatches}"
        )

    incompatible = backbone_model.load_state_dict(backbone_state, strict=False)
    expected_missing = sorted(key for key in model_state if key.startswith(head_prefix))
    if sorted(incompatible.missing_keys) != expected_missing:
        raise RuntimeError(f"Unexpected missing model keys: {incompatible.missing_keys}")
    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected model keys: {incompatible.unexpected_keys}")
    print(f"Loaded ImageNet backbone from {checkpoint_path}")
    print("Initialized the two-output gaze head randomly")
    return checkpoint


def load_checkpoint_ge(model, cfg):
    """
    Load pretrained weights into an already-defined model.
    Handles:
        - Strict, complete gaze restoration for datasets other than ImageNet
        - Backbone-only ImageNet initialization, including a direct model_path
        - Model-zoo checkpoint lookup when no direct model_path is provided
    """
    dataset = (getattr(cfg.model, "pretrained_dataset_name", None) or "").lower()
    model_name = cfg.model.model_name

    # Direct model path — highest priority
    if getattr(cfg.model, "model_path", None):
        ckpt_path = str(cfg.model.model_path)
    elif dataset == "imagenet":
        lookup_cfg = SimpleNamespace(model=SimpleNamespace(
            model_name=model_name,
            pretrained_dataset_name=dataset,
            input_shape=cfg.model.input_shape,
            model_precision=getattr(cfg.model, "model_precision", None) or "float32",
        ))
        checkpoint_key = get_model_key(cfg=lookup_cfg)
        if checkpoint_key not in MODEL_CHECKPOINTS:
            raise ValueError(
                f"No registered ImageNet checkpoint for {checkpoint_key}. "
                "Provide cfg.model.model_path or set pretrained=False."
            )
        ckpt_path = urljoin(str(CHECKPOINT_STORAGE_URL_GE).rstrip("/") + "/", MODEL_CHECKPOINTS[checkpoint_key])
    else:
        raise ValueError(
            f'Could not find a pretrained checkpoint for model {model_name} on dataset {dataset}. \n'
            'Provide cfg.model.model_path or use pretrained=False to create an untrained model.'
        )

    if urlparse(ckpt_path).scheme in ("http", "https"):
        ckpt_path = _download_checkpoint(ckpt_path)
    else:
        ckpt_path = Path(ckpt_path)

    if dataset == "imagenet":
        load_imagenet_backbone(model, ckpt_path)
    else:
        model = _load_checkpoint_file(model, ckpt_path)
    if getattr(cfg.model, "model_path", None):
        print(f"Loaded {model_name} pretrained from the provided model_path")
    else:
        print(f"Loaded {model_name} pretrained on {dataset}")
    return model