"""Image augmentations for one uint8 image of shape (H, W, 3).

The standard CIFAR ops (pad + random crop, horizontal flip, cutout) are done
in numpy. Geometric and colour ops use PIL. ``trivial_augment_wide`` wraps
torchvision's TrivialAugmentWide (Mueller & Hutter, ICCV 2021), which picks
one op at a random strength.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from .registry import Param, register


def _pil(x):
    return Image.fromarray(x)


def _np(img):
    return np.asarray(img, dtype=np.uint8).copy()


@register("image", "pad_random_crop", "zero-pad each side, then take a random crop of the original size",
          padding=Param("int", 4, 0, 16))
def pad_random_crop(x, rng, padding):
    if padding == 0:
        return x
    H, W = x.shape[:2]
    xp = np.pad(x, ((padding, padding), (padding, padding), (0, 0)))
    i, j = rng.integers(0, 2 * padding + 1, size=2)
    return xp[i:i + H, j:j + W].copy()


@register("image", "horizontal_flip", "mirror left-right")
def horizontal_flip(x, rng):
    return x[:, ::-1].copy()


@register("image", "cutout", "black out one random square (DeVries & Taylor, 2017)",
          size=Param("int", 16, 1, 32, "side length in pixels"))
def cutout(x, rng, size):
    H, W = x.shape[:2]
    cy, cx = rng.integers(0, H), rng.integers(0, W)
    y0, y1 = max(0, cy - size // 2), min(H, cy + size // 2)
    x0, x1 = max(0, cx - size // 2), min(W, cx + size // 2)
    out = x.copy()
    out[y0:y1, x0:x1] = 0
    return out


@register("image", "rotate", "rotate by a random angle in [-max_degrees, max_degrees]",
          max_degrees=Param("float", 15.0, 0.0, 180.0))
def rotate(x, rng, max_degrees):
    return _np(_pil(x).rotate(float(rng.uniform(-max_degrees, max_degrees)), resample=Image.BILINEAR))


@register("image", "translate", "shift by up to max_fraction of the size in x and y",
          max_fraction=Param("float", 0.125, 0.0, 0.5))
def translate(x, rng, max_fraction):
    H, W = x.shape[:2]
    dx, dy = (rng.uniform(-max_fraction, max_fraction, size=2) * [W, H]).round().astype(int)
    return _np(_pil(x).transform((W, H), Image.AFFINE, (1, 0, dx, 0, 1, dy)))


@register("image", "brightness", "change brightness by a random factor in [1-max_delta, 1+max_delta]",
          max_delta=Param("float", 0.3, 0.0, 0.9))
def brightness(x, rng, max_delta):
    return _np(ImageEnhance.Brightness(_pil(x)).enhance(1 + rng.uniform(-max_delta, max_delta)))


@register("image", "contrast", "change contrast by a random factor in [1-max_delta, 1+max_delta]",
          max_delta=Param("float", 0.3, 0.0, 0.9))
def contrast(x, rng, max_delta):
    return _np(ImageEnhance.Contrast(_pil(x)).enhance(1 + rng.uniform(-max_delta, max_delta)))


@register("image", "saturation", "change colour saturation by a random factor",
          max_delta=Param("float", 0.3, 0.0, 0.9))
def saturation(x, rng, max_delta):
    return _np(ImageEnhance.Color(_pil(x)).enhance(1 + rng.uniform(-max_delta, max_delta)))


@register("image", "grayscale", "convert to grayscale (kept as 3 channels)")
def grayscale(x, rng):
    return np.repeat(_np(ImageOps.grayscale(_pil(x)))[..., None], 3, axis=2)


@register("image", "gaussian_noise", "add pixel noise with std sigma (on the 0-255 scale)",
          sigma=Param("float", 8.0, 0.0, 64.0))
def gaussian_noise(x, rng, sigma):
    return np.clip(x.astype(np.float32) + rng.normal(0, sigma, size=x.shape), 0, 255).astype(np.uint8)


_TA_CACHE = {}


@register("image", "trivial_augment_wide",
          "TrivialAugment: one random op (rotate, shear, colour, posterize, ...) at a random strength",
          num_magnitude_bins=Param("int", 31, 2, 64))
def trivial_augment_wide(x, rng, num_magnitude_bins):
    import torch
    from torchvision.transforms import TrivialAugmentWide

    ta = _TA_CACHE.get(num_magnitude_bins)
    if ta is None:
        ta = _TA_CACHE[num_magnitude_bins] = TrivialAugmentWide(num_magnitude_bins=num_magnitude_bins)
    # torchvision draws from torch's global RNG. Seed it from our generator for
    # reproducibility, then restore it so training (dropout, init) is unaffected.
    state = torch.get_rng_state()
    torch.manual_seed(int(rng.integers(0, 2**31 - 1)))
    try:
        return _np(ta(_pil(x)))
    finally:
        torch.set_rng_state(state)
