"""Time-series augmentations for univariate series x of shape (L,).

Implementations follow the standard definitions used by Um et al. (2017),
Le Guennec et al. (2016) and Iwana & Uchida (2021), which Gao et al. (2025)
also use. Every op returns a series of the SAME length, so augmented data can
be stacked with the originals.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from .registry import Param, register


def _resample(x: np.ndarray, length: int) -> np.ndarray:
    if len(x) == length:
        return x
    src = np.linspace(0, 1, num=len(x))
    dst = np.linspace(0, 1, num=length)
    return np.interp(dst, src, x)


def _random_curve(L: int, sigma: float, knots: int, rng) -> np.ndarray:
    """Smooth random curve around 1.0 through knots+2 points."""
    xs = np.linspace(0, L - 1, num=knots + 2)
    ys = rng.normal(loc=1.0, scale=sigma, size=knots + 2)
    return CubicSpline(xs, ys)(np.arange(L))


@register("timeseries", "jitter", "add Gaussian noise to every point",
          sigma=Param("float", 0.03, 0.0, 1.0, "noise std, in units of the (z-normalised) signal"))
def jitter(x, rng, sigma):
    return x + rng.normal(0.0, sigma, size=x.shape)


@register("timeseries", "scaling", "multiply the whole series by one random factor ~ N(1, sigma)",
          sigma=Param("float", 0.1, 0.0, 1.0))
def scaling(x, rng, sigma):
    return x * rng.normal(1.0, sigma)


@register("timeseries", "magnitude_warp", "multiply by a smooth random curve (local amplitude changes)",
          sigma=Param("float", 0.2, 0.0, 1.0), knots=Param("int", 4, 1, 20))
def magnitude_warp(x, rng, sigma, knots):
    return x * _random_curve(len(x), sigma, knots, rng)


@register("timeseries", "time_warp", "smoothly speed up / slow down different parts of the series",
          sigma=Param("float", 0.2, 0.0, 1.0), knots=Param("int", 4, 1, 20))
def time_warp(x, rng, sigma, knots):
    L = len(x)
    speed = np.clip(_random_curve(L, sigma, knots, rng), 0.05, None)
    t = np.cumsum(speed)
    t = (t - t[0]) / (t[-1] - t[0]) * (L - 1)
    return np.interp(np.arange(L), t, x)


@register("timeseries", "window_slice", "crop a random contiguous window and stretch it back to full length",
          reduce_ratio=Param("float", 0.9, 0.3, 1.0, "share of the series kept"))
def window_slice(x, rng, reduce_ratio):
    L = len(x)
    w = max(2, int(np.ceil(reduce_ratio * L)))
    if w >= L:
        return x
    start = rng.integers(0, L - w + 1)
    return _resample(x[start:start + w], L)


@register("timeseries", "window_warp", "stretch or squeeze one random window, then resample to full length",
          window_ratio=Param("float", 0.1, 0.01, 0.5, "window length as share of the series"),
          scales=Param("floatlist", [0.5, 2.0], 0.1, 4.0, "one factor is picked at random"))
def window_warp(x, rng, window_ratio, scales):
    L = len(x)
    w = max(2, int(np.ceil(window_ratio * L)))
    if w >= L - 1:
        return x
    start = rng.integers(1, L - w)
    scale = float(rng.choice(scales))
    warped = _resample(x[start:start + w], max(2, int(round(w * scale))))
    return _resample(np.concatenate([x[:start], warped, x[start + w:]]), L)


@register("timeseries", "permutation", "cut into random segments and shuffle their order",
          max_segments=Param("int", 5, 2, 20))
def permutation(x, rng, max_segments):
    L = len(x)
    n = int(rng.integers(2, max_segments + 1))
    cuts = np.sort(rng.choice(np.arange(1, L), size=min(n - 1, L - 1), replace=False))
    parts = np.split(x, cuts)
    order = rng.permutation(len(parts))
    return np.concatenate([parts[i] for i in order])


@register("timeseries", "flip_sign", "multiply by -1 (the univariate case of 'rotation')")
def flip_sign(x, rng):
    return -x


@register("timeseries", "smoothing", "moving-average smoothing with a random odd window",
          max_window=Param("int", 5, 3, 31))
def smoothing(x, rng, max_window):
    k = int(rng.choice(np.arange(3, max_window + 1, 2))) if max_window >= 3 else 3
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")
