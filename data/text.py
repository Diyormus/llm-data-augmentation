"""Text datasets: TREC (6 coarse classes) and SST-2 (binary sentiment).

Reference numbers: Wang et al., "Transplant Then Regenerate: A New Paradigm
for Text Data Augmentation" (LMTransplant), arXiv:2508.14723, 2025. It
reports no-aug / EDA / LLM-based augmentation on TREC and SST-2 with
10 examples per class -> use ``n_per_class=10``.

Two ways to load:
  1. HuggingFace ``datasets`` (default, downloads on first use).
  2. Local TSV files in EDA's format: ``label<TAB>sentence`` per line, via
     ``local_dir`` containing ``train.tsv`` and ``test.tsv``.

SST-2 note: the HuggingFace "test" split has hidden labels (-1), so we use
the official *validation* split (872 sentences) as our test set and carve
our own validation set from train, as for every other dataset.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .common import DEFAULT_SEED, DEFAULT_VAL_FRAC, DatasetSplits, make_splits

TREC_CLASSES = ["ABBR", "ENTY", "DESC", "HUM", "LOC", "NUM"]
SST2_CLASSES = ["negative", "positive"]

_HF = {
    # name: (hf path, text field, label field, train split, test split, classes)
    "trec": ("CogComp/trec", "text", "coarse_label", "train", "test", TREC_CLASSES),
    "sst2": ("stanfordnlp/sst2", "sentence", "label", "train", "validation", SST2_CLASSES),
}


def _read_tsv(path: str):
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            label, text = line.split("\t", 1)
            labels.append(int(label))
            texts.append(text)
    return texts, np.asarray(labels)


def load_text(
    name: str,
    local_dir: Optional[str] = None,
    val_frac: float = DEFAULT_VAL_FRAC,
    n_train: Optional[int] = None,
    seed: int = DEFAULT_SEED,
    n_per_class: Optional[int] = None,
) -> DatasetSplits:
    name = name.lower()
    if name not in _HF:
        raise ValueError(f"unknown text dataset {name!r}; choose from {list(_HF)}")
    hf_path, tf, lf, tr_split, te_split, classes = _HF[name]

    if local_dir:
        X_tr, y_tr = _read_tsv(os.path.join(local_dir, "train.tsv"))
        X_te, y_te = _read_tsv(os.path.join(local_dir, "test.tsv"))
        source = f"local:{local_dir}"
    else:
        from datasets import load_dataset  # lazy import: optional dependency

        ds = load_dataset(hf_path)
        X_tr, y_tr = list(ds[tr_split][tf]), np.asarray(ds[tr_split][lf])
        X_te, y_te = list(ds[te_split][tf]), np.asarray(ds[te_split][lf])
        source = f"hf:{hf_path}"

    return make_splits(
        name, "text", X_tr, y_tr, X_te, y_te,
        classes=classes, val_frac=val_frac, n_train=n_train, seed=seed,
        n_per_class=n_per_class, meta={"source": source},
    )
