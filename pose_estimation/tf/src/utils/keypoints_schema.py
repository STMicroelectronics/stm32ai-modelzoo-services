# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""
Keypoint schema helpers for pose estimation.

The number of keypoints (K) only defines tensor sizes. What the keypoints *mean* is
defined by a schema made of:
  - `flip_indices`          left/right permutation used by the flip data augmentation,
  - `skeleton_connections`  connections drawn between keypoints (prediction, embedded app),
  - `oks_sigmas`            per-keypoint OKS standard deviations used by the OKS metric,
  - `keypoint_names`        optional ordered names (documentation / sanity checks only).

Each item can be provided in the `dataset` section of the YAML file. When an item is not
provided, the known presets are used (COCO 17/13 keypoints person, hand 21, head 468/478).
"""

from collections.abc import Sequence
from numbers import Integral, Real
import math

from .connections import skeleton_connections_dict, stm32_to_opencv_colors_dict

DEFAULT_CONNECTION_COLOR = "UTIL_LCD_COLOR_ST_BLUE"

# OKS standard deviations of the known keypoint sets (COCO scale)
_OKS_SIGMAS_PRESETS = {
    17: (0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089),
    13: (0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089),
}


def _is_sequence(value) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _is_int(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def check_nb_keypoints(nb_kpts) -> int:
    """Checks that the number of keypoints is a strictly positive integer."""
    if not _is_int(nb_kpts) or nb_kpts < 1:
        raise ValueError(f"\nThe number of keypoints `dataset.keypoints` must be a strictly positive integer. "
                         f"Received {nb_kpts!r}\nPlease check the 'dataset' section of your configuration file.")
    return int(nb_kpts)


def check_keypoint_names(names, nb_kpts: int = None) -> list:
    """Checks `dataset.keypoint_names`: one unique string per keypoint."""
    if not _is_sequence(names) or not all(isinstance(n, str) and n for n in names):
        raise ValueError("\n`dataset.keypoint_names` must be a list of non-empty strings.\n"
                         "Please check the 'dataset' section of your configuration file.")
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError("\n`dataset.keypoint_names` must not contain duplicated names.\n"
                         "Please check the 'dataset' section of your configuration file.")
    if nb_kpts is not None and len(names) != nb_kpts:
        raise ValueError(f"\n`dataset.keypoint_names` has {len(names)} names but `dataset.keypoints` is {nb_kpts}.\n"
                         "Please check the 'dataset' section of your configuration file.")
    return names


def check_flip_indices(flip_indices, nb_kpts: int = None) -> list:
    """
    Checks `dataset.flip_indices`, the keypoints permutation applied after a flip
    (flip_indices[i] is the index of the keypoint that becomes keypoint i).
    It must be a permutation of range(K) and an involution (flipping twice gives back the original
    labels). Use [0, 1, ..., K-1] if the keypoints have no left/right counterparts.
    """
    if not _is_sequence(flip_indices) or not all(_is_int(i) for i in flip_indices):
        raise ValueError("\n`dataset.flip_indices` must be a list of integers.\n"
                         "Please check the 'dataset' section of your configuration file.")
    flip_indices = [int(i) for i in flip_indices]
    if nb_kpts is not None and len(flip_indices) != nb_kpts:
        raise ValueError(f"\n`dataset.flip_indices` has {len(flip_indices)} values but `dataset.keypoints` is {nb_kpts}.\n"
                         "Please check the 'dataset' section of your configuration file.")
    n = len(flip_indices)
    if sorted(flip_indices) != list(range(n)):
        raise ValueError(f"\n`dataset.flip_indices` must contain every index from 0 to {n - 1} exactly once. "
                         f"Received {flip_indices}\nPlease check the 'dataset' section of your configuration file.")
    if any(flip_indices[flip_indices[i]] != i for i in range(n)):
        raise ValueError(f"\n`dataset.flip_indices` must swap keypoints by pairs (flipping twice must give back the "
                         f"original order). Received {flip_indices}\n"
                         "Please check the 'dataset' section of your configuration file.")
    return flip_indices


def get_flip_indices(nb_kpts: int, flip_indices=None):
    """
    Returns the flip permutation to use: the one of the YAML file if provided, otherwise the known
    preset for this number of keypoints, otherwise None (no known permutation).
    """
    if flip_indices is not None:
        return check_flip_indices(flip_indices, nb_kpts)
    from pose_estimation.tf.src.data_augmentation.swap_list_dict import swap_list_dict
    preset = swap_list_dict.get(nb_kpts)
    return list(preset) if preset is not None else None


def check_oks_sigmas(oks_sigmas, nb_kpts: int = None) -> list:
    """Checks `dataset.oks_sigmas`: one strictly positive finite value per keypoint (COCO scale, e.g. 0.026 to 0.107)."""
    if not _is_sequence(oks_sigmas) or not all(isinstance(s, Real) and not isinstance(s, bool) for s in oks_sigmas):
        raise ValueError("\n`dataset.oks_sigmas` must be a list of numbers.\n"
                         "Please check the 'dataset' section of your configuration file.")
    oks_sigmas = [float(s) for s in oks_sigmas]
    if nb_kpts is not None and len(oks_sigmas) != nb_kpts:
        raise ValueError(f"\n`dataset.oks_sigmas` has {len(oks_sigmas)} values but `dataset.keypoints` is {nb_kpts}.\n"
                         "Please check the 'dataset' section of your configuration file.")
    if not all(math.isfinite(s) and s > 0 for s in oks_sigmas):
        raise ValueError("\n`dataset.oks_sigmas` values must be strictly positive and finite.\n"
                         "Please check the 'dataset' section of your configuration file.")
    return oks_sigmas


def get_oks_sigmas(nb_kpts: int, oks_sigmas=None) -> list:
    """
    Returns the OKS standard deviations to use: the ones of the YAML file if provided, otherwise the known
    preset (17 or 13 keypoints), otherwise the same value for all the keypoints.
    """
    if oks_sigmas is not None:
        return check_oks_sigmas(oks_sigmas, nb_kpts)
    if nb_kpts in _OKS_SIGMAS_PRESETS:
        return list(_OKS_SIGMAS_PRESETS[nb_kpts])
    return [1.0 / nb_kpts] * nb_kpts


def check_skeleton_connections(connections, nb_kpts: int = None) -> list:
    """
    Checks `dataset.skeleton_connections` and returns it in the canonical [[i, j, color], ...] form.
    Each connection is [i, j] or [i, j, color] with i and j keypoint indices (starting at 0) and color
    one of the UTIL_LCD_COLOR_* names of `stm32_to_opencv_colors_dict`. An empty list means that no
    connection is drawn.
    """
    if not _is_sequence(connections):
        raise ValueError("\n`dataset.skeleton_connections` must be a list of [i, j] or [i, j, color] connections.\n"
                         "Please check the 'dataset' section of your configuration file.")
    result = []
    for c in connections:
        if not _is_sequence(c) or len(c) not in (2, 3) or not _is_int(c[0]) or not _is_int(c[1]):
            raise ValueError(f"\nInvalid connection {c!r} in `dataset.skeleton_connections`: expected [i, j] or [i, j, color].\n"
                             "Please check the 'dataset' section of your configuration file.")
        i, j = int(c[0]), int(c[1])
        color = c[2] if len(c) == 3 else DEFAULT_CONNECTION_COLOR
        if min(i, j) < 0 or (nb_kpts is not None and max(i, j) >= nb_kpts):
            raise ValueError(f"\nInvalid connection {c!r} in `dataset.skeleton_connections`: indices must be different and "
                             f"in the range [0, {'K-1' if nb_kpts is None else nb_kpts - 1}].\n"
                             "Please check the 'dataset' section of your configuration file.")
        if color not in stm32_to_opencv_colors_dict:
            raise ValueError(f"\nUnknown color {color!r} in `dataset.skeleton_connections`. "
                             f"Supported colors: {list(stm32_to_opencv_colors_dict)}\n"
                             "Please check the 'dataset' section of your configuration file.")
        result.append([i, j, color])
    return result


def get_skeleton_connections(class_name: str, nb_kpts: int, skeleton_connections=None):
    """
    Returns the connections to draw: the ones of the YAML file if provided, otherwise the known skeleton
    of this class and number of keypoints, otherwise None (unknown skeleton, only the points are drawn).
    """
    if skeleton_connections is not None:
        return check_skeleton_connections(skeleton_connections, nb_kpts)
    return skeleton_connections_dict.get(class_name, {}).get(nb_kpts)


def describe_known_skeletons() -> str:
    """Human readable list of the built-in skeletons."""
    return " | ".join(f"{name}: {list(sizes)}" for name, sizes in skeleton_connections_dict.items())


def check_dataset_keypoint_schema(dataset_cfg) -> None:
    """
    Validates the keypoint schema items of the 'dataset' section (when they are provided) and
    stores `skeleton_connections` in its canonical form.
    """
    nb_kpts = getattr(dataset_cfg, "keypoints", None)
    if nb_kpts is not None:
        nb_kpts = check_nb_keypoints(nb_kpts)

    if getattr(dataset_cfg, "keypoint_names", None) is not None:
        dataset_cfg.keypoint_names = check_keypoint_names(dataset_cfg.keypoint_names, nb_kpts)
    if getattr(dataset_cfg, "flip_indices", None) is not None:
        dataset_cfg.flip_indices = check_flip_indices(dataset_cfg.flip_indices, nb_kpts)
    if getattr(dataset_cfg, "oks_sigmas", None) is not None:
        dataset_cfg.oks_sigmas = check_oks_sigmas(dataset_cfg.oks_sigmas, nb_kpts)
    if getattr(dataset_cfg, "skeleton_connections", None) is not None:
        dataset_cfg.skeleton_connections = check_skeleton_connections(dataset_cfg.skeleton_connections, nb_kpts)
