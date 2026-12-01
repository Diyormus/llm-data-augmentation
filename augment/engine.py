"""Executes an AugSpec on data.

    aug = Augmenter(spec, seed=0)
    X_aug, y_aug = aug.expand(X_train, y_train)   # offline: originals + copies
    x2 = aug(x)                                   # online: one sample, fresh randomness

The engine only ever sees single samples, so the same code serves text,
images and time series.
"""
from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np

from .registry import get_op
from .spec import AugSpec, parse_spec


class Augmenter:
    def __init__(self, spec, seed: int = 0):
        self.spec: AugSpec = parse_spec(spec)
        self.rng = np.random.default_rng(seed)
        self._ops = []
        for op in self.spec.ops:
            info = get_op(self.spec.modality, op.name)
            params, _ = info.resolve(op.params)  # already validated
            self._ops.append((info, op.p, params))
        if self.spec.compose == "one_of" and self._ops:
            w = np.array([p for _, p, _ in self._ops], dtype=float)
            self._weights = w / w.sum()

    @property
    def is_empty(self) -> bool:
        return self.spec.is_empty

    def augment_one(self, x: Any, rng: np.random.Generator) -> Any:
        if not self._ops:
            return x
        if self.spec.compose == "one_of":
            i = rng.choice(len(self._ops), p=self._weights)
            info, _, params = self._ops[i]
            return info.fn(x, rng, **params)
        for info, p, params in self._ops:
            if rng.random() < p:
                x = info.fn(x, rng, **params)
        return x

    def __call__(self, x: Any) -> Any:
        return self.augment_one(x, self.rng)

    def expand(self, X, y) -> Tuple[Any, np.ndarray]:
        """Offline augmentation: keep every original and add n copies of each."""
        y = np.asarray(y)
        n = self.spec.n_aug_per_sample
        if self.is_empty or self.spec.mode == "online" or n == 0:
            return X, y
        new_X: List[Any] = []
        new_y: List[Any] = []
        for xi, yi in zip(X, y):
            for _ in range(n):
                new_X.append(self.augment_one(_copy(xi), self.rng))
                new_y.append(yi)
        if isinstance(X, np.ndarray):
            X_out = np.concatenate([X, np.stack(new_X).astype(X.dtype)])
        else:
            X_out = list(X) + new_X
        return X_out, np.concatenate([y, np.asarray(new_y, dtype=y.dtype)])


def _copy(x):
    return x.copy() if isinstance(x, np.ndarray) else x
