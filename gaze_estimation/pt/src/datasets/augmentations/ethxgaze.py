# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

from numbers import Real
from torchvision import transforms


IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)

_SUPPORTED_AUGMENTATION_MODES = {"none", "gaze"}


def _resolve_image_size(input_size):
    if isinstance(input_size, int):
        if input_size <= 0:
            raise ValueError(f"input_size must be positive, got {input_size}")
        return input_size, input_size

    if not isinstance(input_size, (tuple, list)) or len(input_size) not in (2, 3):
        raise ValueError(
            f"Expected input_size to be an integer, (H, W), or (C, H, W), got {input_size}"
        )

    height, width = input_size[-2:]
    if not isinstance(height, int) or not isinstance(width, int) or height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive integers, got {(height, width)}")
    return height, width


def _validate_normalization(mean, std):
    if len(mean) != 3 or len(std) != 3:
        raise ValueError("mean and std must each contain three channel values")
    if any(not isinstance(value, Real) for value in (*mean, *std)):
        raise TypeError("mean and std values must be real numbers")
    if any(value <= 0 for value in std):
        raise ValueError("std values must be greater than zero")


def _validate_probability(value, name):
    if not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")


def get_ethxgaze_transforms(
    input_size,
    mean=IMAGENET_DEFAULT_MEAN,
    std=IMAGENET_DEFAULT_STD,
    augmentation_mode="none",
    color_jitter=0.0,
    blur_prob=0.0,
):
    """Build standalone ETH-XGaze training and evaluation transforms.

    The official ETH-XGaze loader only converts images to tensors and applies
    ImageNet normalization. ``augmentation_mode="gaze"`` optionally adds
    photometric transforms that do not change gaze or head-pose labels.
    """
    image_size = _resolve_image_size(input_size)
    mode = str(augmentation_mode).lower()
    if mode not in _SUPPORTED_AUGMENTATION_MODES:
        choices = ", ".join(sorted(_SUPPORTED_AUGMENTATION_MODES))
        raise ValueError(f'Unsupported augmentation_mode "{augmentation_mode}". Choices: {choices}')

    _validate_normalization(mean, std)
    _validate_probability(color_jitter, "color_jitter")
    _validate_probability(blur_prob, "blur_prob")

    resize = transforms.Resize(
        image_size,
        interpolation=transforms.InterpolationMode.BILINEAR,
        antialias=True,
    )
    normalize = transforms.Normalize(mean=mean, std=std)

    train_transforms = [resize]
    if mode == "gaze":
        if color_jitter > 0:
            train_transforms.append(
                transforms.ColorJitter(
                    brightness=color_jitter,
                    contrast=color_jitter,
                    saturation=color_jitter,
                    hue=0.0,
                )
            )
        if blur_prob > 0:
            train_transforms.append(
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))],
                    p=blur_prob,
                )
            )

    train_transforms.extend((transforms.ToTensor(), normalize))
    eval_transforms = transforms.Compose((resize, transforms.ToTensor(), normalize))
    return transforms.Compose(train_transforms), eval_transforms
