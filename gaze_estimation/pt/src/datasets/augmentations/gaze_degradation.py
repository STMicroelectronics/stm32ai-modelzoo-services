# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Standalone deployment-like degradation for gaze estimation, configured by numeric settings.

The order of both operations and random draws matches the ST-ResNet deployment
data pipeline. In particular, fixed uniform ranges do not consume random draws,
whereas probability checks and face-resolution/JPEG integer draws still do.
"""

import io
import math
import random
from dataclasses import asdict, dataclass
from numbers import Integral, Real
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as vision_functional

from .ethxgaze import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD


def _validate_real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _validate_integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def _normalization_parameters(mean, std):
    try:
        mean, std = tuple(mean), tuple(std)
    except TypeError as error:
        raise TypeError("mean and std must be sequences of three real numbers") from error
    if len(mean) != 3 or len(std) != 3:
        raise ValueError("mean and std must each contain three channel values")
    for name, values in (("mean", mean), ("std", std)):
        for value in values:
            _validate_real(value, name)
    if any(value <= 0 for value in std):
        raise ValueError("std values must be greater than zero")
    return mean, std


@dataclass(frozen=True)
class GazeDegradationConfig:
    """Numeric degradation settings; no named profiles or external dependencies.

    Fractions describe symmetric ranges around zero (translation) or one
    (scale, brightness and contrast). Scale must stay strictly positive.
    Blur may be disabled with zero sigma; gamma must always be positive.
    """

    gaze_input_size: int = 224
    detector_input_size: int = 128
    crop_from_detector_tensor_probability: float = 0.5
    box_translation_fraction: float = 0.08
    box_scale_fraction: float = 0.15
    min_face_resolution: int = 56
    max_face_resolution: int = 128
    blur_probability: float = 0.35
    blur_sigma_min: float = 0.2
    blur_sigma_max: float = 1.8
    brightness_fraction: float = 0.20
    contrast_fraction: float = 0.20
    gamma_min: float = 0.80
    gamma_max: float = 1.25
    noise_std_max: float = 0.025
    jpeg_probability: float = 0.25
    jpeg_quality_min: int = 45
    jpeg_quality_max: int = 90

    def __post_init__(self):
        self.validate()

    def validate(self):
        for name in (
            "gaze_input_size", "detector_input_size",
            "min_face_resolution", "max_face_resolution",
        ):
            _validate_integer(getattr(self, name), name)
        if self.max_face_resolution < self.min_face_resolution:
            raise ValueError("max_face_resolution must be >= min_face_resolution")

        for name in (
            "crop_from_detector_tensor_probability", "blur_probability",
            "jpeg_probability", "box_translation_fraction",
            "brightness_fraction", "contrast_fraction",
        ):
            value = getattr(self, name)
            _validate_real(value, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")

        _validate_real(self.box_scale_fraction, "box_scale_fraction")
        if not 0.0 <= self.box_scale_fraction < 1.0:
            raise ValueError("box_scale_fraction must be in [0, 1)")

        for name in ("blur_sigma_min", "blur_sigma_max", "noise_std_max"):
            value = getattr(self, name)
            _validate_real(value, name)
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.blur_sigma_max < self.blur_sigma_min:
            raise ValueError("blur_sigma_max must be >= blur_sigma_min")

        for name in ("gamma_min", "gamma_max"):
            value = getattr(self, name)
            _validate_real(value, name)
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.gamma_max < self.gamma_min:
            raise ValueError("gamma_max must be >= gamma_min")

        for name in ("jpeg_quality_min", "jpeg_quality_max"):
            value = getattr(self, name)
            _validate_integer(value, name)
            if value > 100:
                raise ValueError(f"{name} must be in [1, 100], got {value}")
        if self.jpeg_quality_max < self.jpeg_quality_min:
            raise ValueError("jpeg_quality_max must be >= jpeg_quality_min")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class GazeDegradationMetadata:
    """Sampled parameters in the reference pipeline's eleven-value tensor order."""

    crop_from_detector_tensor: bool
    translate_x_fraction: float
    translate_y_fraction: float
    box_scale: float
    face_resolution: int
    blur_sigma: float
    brightness_factor: float
    contrast_factor: float
    gamma: float
    noise_std: float
    jpeg_quality: int

    def to_tensor(self):
        return torch.tensor(
            [
                float(self.crop_from_detector_tensor),
                self.translate_x_fraction,
                self.translate_y_fraction,
                self.box_scale,
                float(self.face_resolution),
                self.blur_sigma,
                self.brightness_factor,
                self.contrast_factor,
                self.gamma,
                self.noise_std,
                float(self.jpeg_quality),
            ],
            dtype=torch.float32,
        )


class GazeDegradationTransform:
    """Apply detector/crop, resolution, photometric, JPEG and noise degradation."""

    def __init__(
        self,
        config: GazeDegradationConfig,
        mean=IMAGENET_DEFAULT_MEAN,
        std=IMAGENET_DEFAULT_STD,
    ):
        if not isinstance(config, GazeDegradationConfig):
            raise TypeError("config must be a GazeDegradationConfig")
        config.validate()
        self.config = config
        self.mean, self.std = _normalization_parameters(mean, std)

    @staticmethod
    def _uniform(rng: random.Random, low: float, high: float):
        return low if low == high else rng.uniform(low, high)

    def sample_metadata(self, rng: random.Random):
        config = self.config
        use_detector_tensor = (
            rng.random() < config.crop_from_detector_tensor_probability
        )
        translate_x = self._uniform(
            rng, -config.box_translation_fraction, config.box_translation_fraction,
        )
        translate_y = self._uniform(
            rng, -config.box_translation_fraction, config.box_translation_fraction,
        )
        box_scale = self._uniform(
            rng, 1.0 - config.box_scale_fraction, 1.0 + config.box_scale_fraction,
        )
        face_resolution = rng.randint(
            config.min_face_resolution, config.max_face_resolution,
        )
        blur_sigma = (
            self._uniform(rng, config.blur_sigma_min, config.blur_sigma_max)
            if rng.random() < config.blur_probability
            else 0.0
        )
        brightness_factor = self._uniform(
            rng, 1.0 - config.brightness_fraction, 1.0 + config.brightness_fraction,
        )
        contrast_factor = self._uniform(
            rng, 1.0 - config.contrast_fraction, 1.0 + config.contrast_fraction,
        )
        gamma = self._uniform(rng, config.gamma_min, config.gamma_max)
        noise_std = self._uniform(rng, 0.0, config.noise_std_max)
        jpeg_quality = (
            rng.randint(config.jpeg_quality_min, config.jpeg_quality_max)
            if rng.random() < config.jpeg_probability
            else 100
        )
        return GazeDegradationMetadata(
            crop_from_detector_tensor=use_detector_tensor,
            translate_x_fraction=translate_x,
            translate_y_fraction=translate_y,
            box_scale=box_scale,
            face_resolution=face_resolution,
            blur_sigma=blur_sigma,
            brightness_factor=brightness_factor,
            contrast_factor=contrast_factor,
            gamma=gamma,
            noise_std=noise_std,
            jpeg_quality=jpeg_quality,
        )

    @staticmethod
    def _jpeg_roundtrip(image: Image.Image, quality: int):
        if quality >= 100:
            return image
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")

    def __call__(
        self,
        image_rgb,
        rng: Optional[random.Random] = None,
        metadata: Optional[GazeDegradationMetadata] = None,
    ):
        if rng is None:
            rng = random.Random(random.randrange(2**63))
        if metadata is None:
            metadata = self.sample_metadata(rng)

        if not isinstance(image_rgb, Image.Image):
            image = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8), mode="RGB")
        else:
            image = image_rgb.convert("RGB")

        if metadata.crop_from_detector_tensor:
            image = vision_functional.resize(
                image,
                [self.config.detector_input_size, self.config.detector_input_size],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )

        width, height = image.size
        translate = [
            int(round(-metadata.translate_x_fraction * width)),
            int(round(-metadata.translate_y_fraction * height)),
        ]
        image = vision_functional.affine(
            image,
            angle=0.0,
            translate=translate,
            scale=1.0 / metadata.box_scale,
            shear=[0.0, 0.0],
            interpolation=InterpolationMode.BILINEAR,
            fill=[0, 0, 0],
        )
        image = vision_functional.resize(
            image,
            [metadata.face_resolution, metadata.face_resolution],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        image = vision_functional.resize(
            image,
            [self.config.gaze_input_size, self.config.gaze_input_size],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        if metadata.blur_sigma > 0.0:
            image = vision_functional.gaussian_blur(
                image,
                kernel_size=[5, 5],
                sigma=[metadata.blur_sigma, metadata.blur_sigma],
            )
        image = vision_functional.adjust_brightness(image, metadata.brightness_factor)
        image = vision_functional.adjust_contrast(image, metadata.contrast_factor)
        image = vision_functional.adjust_gamma(image, metadata.gamma)
        image = self._jpeg_roundtrip(image, metadata.jpeg_quality)

        tensor = vision_functional.to_tensor(image)
        if metadata.noise_std > 0.0:
            noise = torch.randn(
                tensor.shape,
                generator=torch.Generator().manual_seed(rng.randrange(2**31)),
                dtype=tensor.dtype,
            ) * metadata.noise_std
            tensor = torch.clamp(tensor + noise, 0.0, 1.0)
        tensor = vision_functional.normalize(tensor, self.mean, self.std)
        return tensor, metadata


def clean_gaze_transform(
    image_rgb,
    image_size: int,
    mean=IMAGENET_DEFAULT_MEAN,
    std=IMAGENET_DEFAULT_STD,
):
    """Bilinear resize, tensor conversion and normalization, with no randomness."""
    _validate_integer(image_size, "image_size")
    mean, std = _normalization_parameters(mean, std)
    if not isinstance(image_rgb, Image.Image):
        image = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8), mode="RGB")
    else:
        image = image_rgb.convert("RGB")
    image = vision_functional.resize(
        image,
        [image_size, image_size],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    tensor = vision_functional.to_tensor(image)
    return vision_functional.normalize(tensor, mean, std)