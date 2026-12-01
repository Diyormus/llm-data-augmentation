"""Time-series datasets from the UCR 2018 archive.

Paper: Gao, Liu & Li, "Data Augmentation for Time-Series Classification:
An Extensive Empirical Study and Comprehensive Survey", JAIR 2025
(arXiv:2310.10060). ~20 methods on 15 UCR datasets, ResNet + LSTM.

Two ways to load:
  1. Local archive (recommended, no network at run time): download
     ``UCRArchive_2018.zip`` once from https://www.cs.ucr.edu/~eamonn/time_series_data_2018/
     and point ``ucr_root`` at the extracted folder. Each dataset lives in
     ``<root>/<Name>/<Name>_TRAIN.tsv`` and ``_TEST.tsv`` (first column = label).
  2. ``aeon`` (``pip install aeon``), which downloads single datasets on demand.

Series are returned as float32 arrays of shape (N, L). Missing values
(present in a few variable-length UCR sets) are linearly interpolated.
Labels are re-encoded to 0..C-1.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .common import DEFAULT_SEED, DEFAULT_VAL_FRAC, DatasetSplits, make_splits

# Shortlist: all five are among the 15 datasets in Gao et al. (2025), so we
# can compare against their per-dataset results. Final pick in datasets.md.
SHORTLIST = ["Strawberry", "ECG5000", "GunPointAgeSpan", "CBF", "PowerCons"]


def _read_ucr_tsv(path: str):
    arr = np.loadtxt(path, delimiter="\t", dtype=np.float64)
    return arr[:, 1:], arr[:, 0]


def _fill_nan(X: np.ndarray) -> np.ndarray:
    if not np.isnan(X).any():
        return X
    X = X.copy()
    t = np.arange(X.shape[1])
    for row in X:
        m = np.isnan(row)
        if m.any() and (~m).any():
            row[m] = np.interp(t[m], t[~m], row[~m])
    return np.nan_to_num(X)


def _encode(y_tr, y_te):
    classes = sorted(np.unique(np.concatenate([y_tr, y_te])).tolist())
    lut = {c: i for i, c in enumerate(classes)}
    return (np.array([lut[v] for v in y_tr]), np.array([lut[v] for v in y_te]),
            [_label_name(c) for c in classes])


def _label_name(c) -> str:
    """'1.0' / 1.0 -> '1'; anything non-numeric stays as it is (aeon gives strings)."""
    try:
        f = float(c)
        return str(int(f)) if f.is_integer() else str(c)
    except (TypeError, ValueError):
        return str(c)


def load_timeseries(
    name: str,
    ucr_root: Optional[str] = None,
    val_frac: float = DEFAULT_VAL_FRAC,
    n_train: Optional[int] = None,
    seed: int = DEFAULT_SEED,
    n_per_class: Optional[int] = None,
    z_normalize: bool = False,
) -> DatasetSplits:
    if ucr_root:
        X_tr, y_tr = _read_ucr_tsv(os.path.join(ucr_root, name, f"{name}_TRAIN.tsv"))
        X_te, y_te = _read_ucr_tsv(os.path.join(ucr_root, name, f"{name}_TEST.tsv"))
        source = f"local:{ucr_root}"
    else:
        from aeon.datasets import load_classification  # lazy import

        X_tr, y_tr = load_classification(name, split="train")
        X_te, y_te = load_classification(name, split="test")
        X_tr, X_te = X_tr[:, 0, :], X_te[:, 0, :]  # (N, 1, L) -> (N, L)
        source = "aeon"

    X_tr = _fill_nan(np.asarray(X_tr, dtype=np.float64))
    X_te = _fill_nan(np.asarray(X_te, dtype=np.float64))
    if z_normalize:  # UCR series are mostly pre-normalised already
        def zn(X):
            mu, sd = X.mean(1, keepdims=True), X.std(1, keepdims=True)
            return (X - mu) / np.where(sd == 0, 1, sd)
        X_tr, X_te = zn(X_tr), zn(X_te)

    y_tr, y_te, classes = _encode(np.asarray(y_tr), np.asarray(y_te))
    return make_splits(
        name, "timeseries", X_tr.astype(np.float32), y_tr,
        X_te.astype(np.float32), y_te,
        classes=classes, val_frac=val_frac, n_train=n_train, seed=seed,
        n_per_class=n_per_class,
        meta={"source": source, "length": int(X_tr.shape[1])},
    )
