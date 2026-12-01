"""Image dataset: CIFAR-10.

Paper: Müller & Hutter, "TrivialAugment: Tuning-free Yet State-of-the-Art
Data Augmentation", ICCV 2021 (torchvision.transforms.TrivialAugmentWide).

Images are returned as uint8 numpy arrays of shape (N, 32, 32, 3) so the
augmentation engine can work on raw pixels; normalisation happens in the
model's transform, not here.

``n_train`` lets us run the reduced-budget experiments (e.g. 10% of CIFAR)
that keep a training run short enough for the Phase 3/4 loops.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .common import DEFAULT_SEED, DEFAULT_VAL_FRAC, DatasetSplits, make_splits

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def load_image(
    name: str = "cifar10",
    root: str = "./.cache/cifar10",
    val_frac: float = DEFAULT_VAL_FRAC,
    n_train: Optional[int] = None,
    seed: int = DEFAULT_SEED,
    n_per_class: Optional[int] = None,
) -> DatasetSplits:
    if name.lower() != "cifar10":
        raise ValueError("only 'cifar10' is supported")
    from torchvision.datasets import CIFAR10  # lazy import

    tr = CIFAR10(root=root, train=True, download=True)
    te = CIFAR10(root=root, train=False, download=True)
    X_tr, y_tr = np.asarray(tr.data, dtype=np.uint8), np.asarray(tr.targets)
    X_te, y_te = np.asarray(te.data, dtype=np.uint8), np.asarray(te.targets)

    return make_splits(
        "cifar10", "image", X_tr, y_tr, X_te, y_te,
        classes=CIFAR10_CLASSES, val_frac=val_frac, n_train=n_train, seed=seed,
        n_per_class=n_per_class,
        meta={"source": "torchvision", "shape": "N,32,32,3 uint8"},
    )
