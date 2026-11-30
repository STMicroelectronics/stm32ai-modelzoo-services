# Semantic Segmentation data augmentation (TensorFlow)


## 1. Introduction

Data augmentation has proved an effective technique to reduce the overfit of a network and make it generalize better. It is generally useful when you have a small dataset or a dataset that is too easy for the network to learn.

A set of image and segmentation-mask augmentation functions is available for TensorFlow training. Image transforms use TensorFlow operations; geometric transforms are applied consistently to both images and their segmentation masks.

Configure the built-in transforms in the `data_augmentation` section of the YAML file. They run during TensorFlow training only; they are not applied during evaluation or quantization. This page documents the TensorFlow pipeline. PyTorch training uses a separate transform pipeline.

The built-in pipeline also supports periodic resizing during training. Extending the set of transforms requires modifying the TensorFlow augmentation implementation; a `custom_data_augmentation` YAML section is not currently supported.

## 2. Specifying your data augmentation

The data augmentation transforms to apply to the input images are specified in the configuration file using a `data_augmentation` section, as illustrated in the YAML code below:

```yaml
data_augmentation:   
  random_contrast:
    factor: 0.4
    change_rate: 1.0
  random_gaussian_noise:
    stddev: (0.0001, 0.005)
  random_posterize:
    bits: (4, 8)
    change_rate: 0.025
  random_brightness:
    factor: 0.3
    change_rate: 1.0
  random_flip:
    mode: horizontal_and_vertical
    change_rate: 0.5
```

The configured transforms are applied in YAML order. The dispatcher receives both the image batch and its ground-truth mask batch; color/intensity transforms modify images, while geometric transforms apply the corresponding spatial operation to images and masks. For example, the implementation is called in training as follows:
```python
images, gt_labels = data_augmentation(
    images,
    gt_labels,
    config=config,
    pixels_range=pixels_range,
    batch_info=batch_info,
)
```

The YAML keys select supported transform names, and the nested keys provide their arguments. Unknown transform names or arguments raise an error. Each transform can appear only once in the YAML mapping.

Arguments not specified in the configuration use that transform's defaults. A documented default of `None` means no value is supplied by default; for parameters required by a transform, provide a concrete value in YAML. `pixels_range` is supplied internally and must not be set in YAML.

## 3. Available data augmentation functions

The built-in transforms exposed by the TensorFlow dispatcher are listed below. Color and image-quality transforms affect images only; spatial transforms affect both images and masks.

| Transform | Effect |
|:--|:--|
| `random_contrast`, `random_brightness`, `random_gamma` | Adjust image contrast, brightness, or gamma |
| `random_hue`, `random_saturation`, `random_value`, `random_hsv` | Adjust HSV color components (RGB input required) |
| `random_rgb_to_hsv`, `random_rgb_to_grayscale` | Convert RGB images to HSV or grayscale |
| `random_sharpness`, `random_posterize`, `random_invert`, `random_solarize`, `random_autocontrast` | Modify image sharpness, color depth, pixel values, or contrast |
| `random_blur`, `random_gaussian_noise` | Blur images or add Gaussian noise |
| `random_crop`, `random_flip`, `random_translation`, `random_rotation`, `random_shear`, `random_shear_x`, `random_shear_y`, `random_zoom` | Apply spatial transforms to images and segmentation masks |
| `random_periodic_resizing` | Change the training image/mask resolution according to the configured schedule |

JPEG-quality adjustment and histogram equalization are not exposed by the semantic-segmentation dispatcher. The implementations are in `semantic_segmentation/tf/src/data_augmentation/` and `common/data_augmentation/`.


## 4. Setting the rate of change

Most random transforms have a `change_rate` argument that controls the probability that each image in a batch is transformed.

For example, if you set the `change_rate` argument of a given function to 0.25, the function will change 25% of the input images on average, leaving 75% unchanged. If you set it to 1.0, all the images will be changed by the function. If you set it to 0.0, no images will be changed (the function has no effect).

The defaults are transform-specific. For example, `random_flip` defaults to 0.5, `random_crop` to 0.9, `random_rgb_to_hsv`, `random_rgb_to_grayscale`, `random_invert`, `random_solarize`, and `random_autocontrast` to 0.25, and most other random transforms to 1.0. `random_periodic_resizing` uses a schedule rather than `change_rate`.


## 5. How the augmentation pipeline works

### 5.1 The Master Data Augmentation (MDA) function

For each training batch, the TensorFlow training model calls `data_augmentation()` with the images, ground-truth labels, configuration dictionary, pixel range, and batch information. It applies the configured transforms in YAML order and returns the augmented images and labels.

### 5.2 Arguments and shapes

`images` and `gt_labels` are batched TensorFlow tensors with shape `[batch, height, width, channels]` and `[batch, height, width, 1]`, respectively. `config` comes from the YAML `data_augmentation` section. `pixels_range` is computed by the training setup. `batch_info` is an internal three-element TensorFlow variable used by periodic resizing; it is not a user-facing four-element batch/epoch structure.

The trainer currently calls the built-in `data_augmentation()` function directly. To add a transform or replace this function, update the TensorFlow training/augmentation code; there is no YAML `custom_data_augmentation` hook in the current workflow.

## Exhibit A: Color transforms
### A.1 random_contrast

The `random_contrast` function randomly changes the contrast of input images.

| Argument| Default value| Usage |
|:---------|:------|:------|
| `factor` | None | A non-negative scalar or a tuple of 2 floats. A scalar `v` samples a contrast multiplier from `(1 - v, 1 + v)`; a tuple specifies the multiplier range directly. Multipliers below 1 decrease contrast, values above 1 increase it, and 1 leaves it unchanged. One multiplier is sampled per image. |
| `change_rate` | 1.0 |  A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

### A.2 random_brightness

The `random_brightness` function randomly changes the brightness of input images.

| Argument| Default value| Usage |
|:---------|:------|:------|
| `factor` | None | A non-negative scalar `v` samples an additive brightness offset from `(-v, v)`; a tuple specifies the offset range directly. One offset is sampled per image. Negative offsets darken, positive offsets brighten, and 0 leaves brightness unchanged. |
| `change_rate` | 1.0 |  A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

### A.3 random_gamma

The `random_gamma` function randomly changes the pixels of input images according to the equation "Out = In**gamma".

| Argument| Default value| Usage |
|:---------|:------|:------|
| `gamma` | None | A tuple of 2 non-negative floats specifying the range from which one gamma value is sampled per image. The output image is darker if gamma is less than 1.0, brighter if it is greater than 1.0, and unchanged if it equals 1.0. |
| `change_rate` | 1.0 |  A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

### A.4 random_hue

The `random_hue` function randomly changes the hue of input RGB images.

Images are first converted to HSV (Hue, Saturation, Value) representation, then a randomly chosen offset is added to the hue channel, and the images are converted back to RGB representation.

This function is not applicable to grayscale images (RGB only).

| Argument| Default value| Usage |
|:---------|:------|:------|
| `delta` | None | A non-negative scalar `v` samples an offset from `(-v, v)`; a tuple specifies the range directly. One hue offset is sampled per image. |
| `change_rate` | 1.0 |  A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

### A.5 random_saturation

The `random_saturation` function randomly changes the saturation of input RGB images.

Images are first converted to HSV (Hue, Saturation, Value) representation, then a randomly chosen offset is added to the saturation channel, and the images are converted back to RGB representation.

This function is not applicable to grayscale images (RGB only).

| Argument| Default value| Usage |
|:---------|:------|:------|
| `delta` | None | A non-negative scalar `v` samples an offset from `(-v, v)`; a tuple specifies the range directly. One saturation offset is sampled per image. |
| `change_rate` | 1.0 |  A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

### A.6 random_value

The `random_value` function randomly changes the value of input RGB images.

Images are first converted to HSV (Hue, Saturation, Value) representation, then a randomly chosen offset is added to the value channel, and the images are converted back to RGB representation.

This function is not applicable to grayscale images (RGB only).

| Argument| Default value| Usage |
|:---------|:------|:------|
| `delta` | None | A non-negative scalar `v` samples an offset from `(-v, v)`; a tuple specifies the range directly. One value offset is sampled per image. |
| `change_rate` | 1.0 |  A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

### A.7 random_hsv

The `random_hsv` function randomly changes the hue, saturation and value of input RGB images. Images are first converted to HSV (Hue, Saturation, Value) representation, then randomly chosen offsets are added to the hue, saturation and value channels. Finally the images are converted back to RGB representation.

This function is not applicable to grayscale images (RGB only).

| Argument| Default value| Usage |
|:---------|:------|:------|
| `hue_delta` | None | A non-negative scalar `v` samples an offset from `(-v, v)`; a tuple specifies the range directly. One offset is sampled per image. |
| `saturation_delta` | None | A non-negative scalar `v` samples an offset from `(-v, v)`; a tuple specifies the range directly. One offset is sampled per image. |
| `value_delta` | None | A non-negative scalar `v` samples an offset from `(-v, v)`; a tuple specifies the range directly. One offset is sampled per image. |
| `change_rate` | 1.0 | A float in the interval [0, 1] controlling the fraction of images transformed on average. |

### A.8 random_rgb_to_hsv

The `random_rgb_to_hsv` function randomly converts input RGB images to HSV (Hue, Saturation, Value) representation.

This function is not applicable to grayscale images (RGB only).

| Argument| Default value| Usage |
|:---------|:------|:------|
| `change_rate` | 0.25 |  A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

### A.9 random_rgb_to_grayscale

The `random_rgb_to_grayscale` function randomly converts input RGB images to grayscale while keeping three channels (the output R, G, and B channels are identical).

| Argument| Default value| Usage |
|:---------|:------|:------|
| `change_rate` | 0.25 |  A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

### A10. random_sharpness

The `random_sharpness` function randomly increases the sharpness of input images. Use the random_blur() function if you want to decrease the sharpness.

| Argument| Default value| Usage |
|:---------|:------|:------|
| `factor` | None | A float or a tuple of 2 floats greater than or equal to 0, specifies the range of values the sharpness factors are sampled
from (one per image). If a scalar value v is used, it is equivalent to the tuple (0, v). The larger the value of the sharpness factor, the more pronounced the sharpening effect is. If the sharpness factor is equal to 0, the images are unchanged. |
| `change_rate` | 1.0 |  A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

### A11. random_posterize

The `random_posterize` function randomly reduces the number of bits used for each color channel of input images. Color contraction occurs when the number of bits is reduced.

| Argument| Default value| Usage |
|:---------|:------|:------|
| `bits` | None | A tuple of 2 integers in the interval [1, 8], specifies the range of values the numbers of bits used to encode pixels are sampled from (one per image). The lower the number of bits, the more degraded the image is. |
| `change_rate` | 1.0 | A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

### A.12 random_invert

The `random_invert` function complements the pixel values of input images across the configured pixel range (for example, `x` becomes `1 - x` for inputs in [0, 1]).

| Argument| Default value| Usage |
|:---------|:------|:------|
| `change_rate` | 0.25 | A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

### A.13 random_solarize

The `random_solarize` function randomly solarizes input images. For each image, a threshold value is sampled in the interval [0, 255]. Pixels at or above the threshold are complemented (`255 - pixel` in the internal [0, 255] range).

| Argument| Default value| Usage |
|:---------|:------|:------|
| `change_rate` | 0.25 | A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

### A.14 random_autocontrast

The `random_autocontrast` function maximizes the contrast of RGB input images; grayscale input is not supported.

For each RGB channel, the cutoff percent of the lightest and darkest pixels is first removed from its histogram. The channel is then remapped so the darkest remaining value becomes black (0) and the lightest becomes white (255).
 
| Argument| Default value| Usage |
|:---------|:------|:------|
| `cutoff` | 10 | An integer in the interval [0, 100] specifying the percentage of pixels to remove from each low and high end of each channel's histogram. If `cutoff` is 0, or if the computed number of pixels removed at either end rounds to 0 for an image, that channel is unchanged. |
| `change_rate` | 0.25 | A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

## Exhibit B: Image-quality transforms
### B.1 random_blur

The `random_blur` function randomly blurs input images using a mean filter. The filter is square with a size that is sampled from a specified range. The larger the filter size, the more pronounced the blur effect is.

| Argument| Default value| Usage |
|:---------|:------|:------|
| `filter_size` | None | An integer or a tuple of 2 integers greater than or equal to 1. A single filter size is sampled for the whole batch; the filter is square, so its width and height are both equal to this size. The larger the filter size, the more pronounced the blur effect is. If the filter size is 1, the images are unchanged. |
| `padding` | 'reflect' | A string: `reflect`, `constant`, or `symmetric` (use lowercase). The type of padding algorithm to use. |
| `constant_values` | 0.0 | A float or integer, the pad value to use in "CONSTANT" padding mode. |
| `change_rate` | 1.0 | A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

### B.2 random_gaussian_noise

The `random_gaussian_noise` function adds gaussian noise to input images. The standard deviations of the gaussian distribution are sampled from a specified range. The mean of the distribution is equal to 0.

The implementation samples one standard deviation for the batch and uses it to generate noise for the batch images.

| Argument| Default value| Usage |
|:---------|:------|:------|
| `stddev` | None | A tuple of 2 floats greater than or equal to 0.0 specifying the range from which the batch standard deviation is sampled. A larger standard deviation adds more noise; 0 adds none. |
| `change_rate` | 1.0 | A float in the interval [0, 1], the number of changed images versus the total number of input images average ratio. For example, if `change_rate` is set to 0.25, 25% of the input images will get changed on average (75% won't get changed). If it is set to 0.0, no images are changed. If it is set to 1.0, all the images are changed. |

## Exhibit C: Geometric transforms for images and masks

These transforms apply corresponding spatial operations to each image and its ground-truth mask so they remain aligned. The affine transforms accept and validate `interpolation`, but the current affine helper casts transformed coordinates to integers (truncating fractional coordinates); it does not use the requested interpolation method. Their accepted `fill_mode` values are `reflect`, `wrap`, `constant`, and `nearest`; currently, `reflect` and `wrap` both wrap coordinates, while `constant` and `nearest` both fill out-of-bounds pixels with `fill_value`. `random_crop` applies its configured interpolation to both images and masks (default: `bilinear`); for class-ID masks, this can create fractional labels when `change_rate` is 1.0. At other change rates, the helper casts labels to `uint8` before mixing. Periodic resizing uses nearest-neighbor interpolation for masks. There is no separate mask-interpolation option. Each transform supports `change_rate` unless stated otherwise.

| Transform | YAML arguments | Defaults |
|:--|:--|:--|
| `random_crop` | `crop_center_x`, `crop_center_y`, `crop_width`, `crop_height`, `interpolation`, `change_rate` | Centers `(0.25, 0.75)`, width/height `(0.6, 0.9)`, `bilinear`, `0.9` |
| `random_flip` | `mode`, `change_rate` | `mode` is required (`horizontal`, `vertical`, or `horizontal_and_vertical`); `0.5` |
| `random_translation` | `width_factor`, `height_factor`, `fill_mode`, `interpolation`, `fill_value`, `change_rate` | Factors required; `reflect`, `bilinear`, `0.0`, `1.0` |
| `random_rotation` | `factor`, `fill_mode`, `interpolation`, `fill_value`, `change_rate` | `factor` required; `reflect`, `bilinear`, `0.0`, `1.0` |
| `random_shear`, `random_shear_x`, `random_shear_y` | `factor`, `fill_mode`, `interpolation`, `fill_value`, `change_rate` | `factor` required; `reflect`, `bilinear`, `0.0`, `1.0` |
| `random_zoom` | `width_factor`, `height_factor`, `fill_mode`, `interpolation`, `fill_value`, `change_rate` | Width factor required; height factor defaults to width factor; `reflect`, `bilinear`, `0.0`, `1.0` |
| `random_periodic_resizing` | `period`, `image_sizes`, `interpolation` | `period` and `image_sizes` are required for the schedule; `bilinear`; no `change_rate` |

`period` and `image_sizes` configure the training callback that selects the current resolution; they are YAML settings, not arguments passed directly to the resize helper. The `period` key must be present, but a null value falls back to 10 batches; use a positive value because zero causes a division-by-zero error. Each `image_sizes` entry is converted to a pair of 32-bit integers by the parser. The callback uses an epoch-local batch index, so the sequence restarts each epoch; its current indexing selects the last listed size for batch index 0, then begins at the first size at batch index 1. For geometric transform argument ranges and fill behavior, see the function definitions in `semantic_segmentation/tf/src/data_augmentation/segm_random_affine.py` and `segm_random_misc.py`.

