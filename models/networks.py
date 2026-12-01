"""Network definitions.

ResNet1D   - the standard time-series ResNet (Wang et al., 2017), the same
             architecture Gao et al. (2025) use: 3 residual blocks with
             64/128/128 filters and kernel sizes 8/5/3.
WideResNet - WRN-d-k for 32x32 images (Zagoruyko & Komodakis, 2016), as used
             in the TrivialAugment paper (WRN-40-2, WRN-28-10).
"""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn

warnings.filterwarnings("ignore", message="Using padding='same' with even kernel")
import torch.nn.functional as F


# ---------------------------------------------------------------- time series
class _Block1D(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv1d(c_in, c_out, 8, padding="same"), nn.BatchNorm1d(c_out), nn.ReLU(),
            nn.Conv1d(c_out, c_out, 5, padding="same"), nn.BatchNorm1d(c_out), nn.ReLU(),
            nn.Conv1d(c_out, c_out, 3, padding="same"), nn.BatchNorm1d(c_out),
        )
        self.short = nn.Sequential(nn.Conv1d(c_in, c_out, 1), nn.BatchNorm1d(c_out))

    def forward(self, x):
        return F.relu(self.convs(x) + self.short(x))


class ResNet1D(nn.Module):
    def __init__(self, n_classes: int, in_channels: int = 1, width: int = 64):
        super().__init__()
        self.blocks = nn.Sequential(
            _Block1D(in_channels, width), _Block1D(width, 2 * width), _Block1D(2 * width, 2 * width)
        )
        self.head = nn.Linear(2 * width, n_classes)

    def forward(self, x):  # x: (N, C, L)
        return self.head(self.blocks(x).mean(dim=-1))


# ---------------------------------------------------------------- images
class _WideBlock(nn.Module):
    def __init__(self, c_in, c_out, stride, drop):
        super().__init__()
        self.bn1, self.conv1 = nn.BatchNorm2d(c_in), nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn2, self.conv2 = nn.BatchNorm2d(c_out), nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.drop = drop
        self.short = None
        if stride != 1 or c_in != c_out:
            self.short = nn.Conv2d(c_in, c_out, 1, stride, bias=False)

    def forward(self, x):
        o = F.relu(self.bn1(x))
        y = self.conv1(o)
        y = F.relu(self.bn2(y))
        if self.drop:
            y = F.dropout(y, p=self.drop, training=self.training)
        y = self.conv2(y)
        return y + (self.short(o) if self.short is not None else x)


class WideResNet(nn.Module):
    def __init__(self, n_classes: int, depth: int = 40, widen: int = 2, drop: float = 0.0):
        super().__init__()
        assert (depth - 4) % 6 == 0, "WRN depth must be 6n+4"
        n = (depth - 4) // 6
        widths = [16, 16 * widen, 32 * widen, 64 * widen]
        layers = [nn.Conv2d(3, widths[0], 3, 1, 1, bias=False)]
        c = widths[0]
        for i, (w, s) in enumerate(zip(widths[1:], [1, 2, 2])):
            for j in range(n):
                layers.append(_WideBlock(c, w, s if j == 0 else 1, drop))
                c = w
        self.features = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(c)
        self.head = nn.Linear(c, n_classes)

    def forward(self, x):
        x = F.relu(self.bn(self.features(x)))
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


def build_image_model(name: str, n_classes: int) -> nn.Module:
    """'wrn-40-2', 'wrn-28-10', 'wrn-16-4', ... ; 'wrn-10-1' is a tiny test model."""
    name = name.lower()
    if name.startswith("wrn-"):
        _, d, k = name.split("-")
        return WideResNet(n_classes, depth=int(d), widen=int(k))
    raise ValueError(f"unknown image model {name!r} (use wrn-<depth>-<width>)")
