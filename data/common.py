"""Shared types and split logic used by every dataset loader.

Every loader returns a ``DatasetSplits`` object with the same fields, so the
Phase 2 pipeline never needs to know which modality it is working with.

Split protocol (identical for all datasets, see datasets.md):
  * The official test split is kept untouched and only used for final numbers.
  * A validation split is carved out of the official training split with a
    stratified ``val_frac`` hold-out and a fixed seed (default 0.2 / 42).
  * Optionally the remaining training set is stratified-subsampled to
    ``n_train`` examples to reproduce low-data regimes (e.g. EDA's N=500).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from sklearn.model_selection import train_test_split

DEFAULT_SEED = 42
DEFAULT_VAL_FRAC = 0.2


@dataclass
class DatasetSplits:
    name: str
    modality: str  # "text" | "image" | "timeseries"
    X_train: Any
    y_train: np.ndarray
    X_val: Any
    y_val: np.ndarray
    X_test: Any
    y_test: np.ndarray
    classes: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def summary(self) -> str:
        def counts(y):
            vals, cnt = np.unique(y, return_counts=True)
            return dict(zip(vals.tolist(), cnt.tolist()))

        lines = [
            f"{self.name} [{self.modality}] classes={self.n_classes}",
            f"  train={len(self.y_train)} val={len(self.y_val)} test={len(self.y_test)}",
            f"  train class counts: {counts(self.y_train)}",
        ]
        if self.modality != "text":
            lines.append(f"  X_train shape: {np.asarray(self.X_train).shape}")
        return "\n".join(lines)


def _take(X, idx):
    """Index either a numpy array or a python list."""
    if isinstance(X, np.ndarray):
        return X[idx]
    return [X[i] for i in idx]


def make_splits(
    name: str,
    modality: str,
    X_train_full,
    y_train_full,
    X_test,
    y_test,
    classes: Optional[list] = None,
    val_frac: float = DEFAULT_VAL_FRAC,
    n_train: Optional[int] = None,
    seed: int = DEFAULT_SEED,
    meta: Optional[dict] = None,
    n_per_class: Optional[int] = None,
) -> DatasetSplits:
    """Carve a stratified validation split and optionally subsample train.

    ``n_train`` keeps the class proportions; ``n_per_class`` takes exactly
    that many examples of every class (the LMTransplant low-resource setting
    uses 10 per class). Use one or the other, not both.
    """
    if n_train is not None and n_per_class is not None:
        raise ValueError("use either n_train or n_per_class, not both")
    y_train_full = np.asarray(y_train_full)
    y_test = np.asarray(y_test)
    idx = np.arange(len(y_train_full))

    stratify = y_train_full if _can_stratify(y_train_full, val_frac) else None
    tr_idx, va_idx = train_test_split(
        idx, test_size=val_frac, random_state=seed, stratify=stratify
    )

    if n_train is not None and n_train < len(tr_idx):
        y_tr = y_train_full[tr_idx]
        strat = y_tr if _can_stratify(y_tr, n_train) else None
        tr_idx, _ = train_test_split(
            tr_idx, train_size=n_train, random_state=seed, stratify=strat
        )

    if n_per_class is not None:
        rng = np.random.default_rng(seed)
        y_tr = y_train_full[tr_idx]
        picked = []
        for c in np.unique(y_tr):
            members = tr_idx[y_tr == c]
            k = min(n_per_class, len(members))
            picked.append(rng.choice(members, size=k, replace=False))
        tr_idx = np.concatenate(picked)

    tr_idx = np.sort(tr_idx)
    va_idx = np.sort(va_idx)
    if classes is None:
        classes = sorted(np.unique(np.concatenate([y_train_full, y_test])).tolist())

    return DatasetSplits(
        name=name,
        modality=modality,
        X_train=_take(X_train_full, tr_idx),
        y_train=y_train_full[tr_idx],
        X_val=_take(X_train_full, va_idx),
        y_val=y_train_full[va_idx],
        X_test=X_test,
        y_test=y_test,
        classes=list(classes),
        meta={"seed": seed, "val_frac": val_frac, "n_train": n_train,
              "n_per_class": n_per_class, **(meta or {})},
    )


def _can_stratify(y: np.ndarray, size) -> bool:
    """Stratification needs >=2 samples per class and enough room per class."""
    _, counts = np.unique(y, return_counts=True)
    if counts.min() < 2:
        return False
    n_split = size if isinstance(size, int) else int(round(size * len(y)))
    return n_split >= len(counts)
