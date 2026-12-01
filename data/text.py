"""Text datasets: TREC (6 coarse classes) and SST-2 (binary sentiment).

Reference numbers: Wang et al., "Transplant Then Regenerate: A New Paradigm
for Text Data Augmentation" (LMTransplant), arXiv:2508.14723, 2025. It
reports no-aug / EDA / LLM-based augmentation on TREC and SST-2 with
10 examples per class -> use ``n_per_class=10``.

Ways to load (tried in this order unless ``local_dir`` is given):
  1. HuggingFace ``datasets``. For TREC we read the Hub's auto-converted
     Parquet copy (``revision="refs/convert/parquet"``), because recent
     ``datasets`` versions refuse the original loading script (trec.py).
  2. TREC only: the original files from the authors' site
     (cogcomp.seas.upenn.edu, train_5500.label / TREC_10.label), cached in
     ~/.cache/llm_augmentation/trec.
  3. Local TSV files in EDA's format: ``label<TAB>sentence`` per line, via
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
    # name: (hf path, revision, text field, label field, train split, test split, classes)
    "trec": ("CogComp/trec", "refs/convert/parquet", "text", "coarse_label", "train", "test",
             TREC_CLASSES),
    "sst2": ("stanfordnlp/sst2", None, "sentence", "label", "train", "validation", SST2_CLASSES),
}

TREC_URLS = {
    "train": "https://cogcomp.seas.upenn.edu/Data/QA/QC/train_5500.label",
    "test": "https://cogcomp.seas.upenn.edu/Data/QA/QC/TREC_10.label",
}
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "llm_augmentation")


def parse_trec_line(line: str):
    """'DESC:manner How did serfdom develop in ?' -> ('How did ...', 2)."""
    label, text = line.strip().split(" ", 1)
    return text.strip(), TREC_CLASSES.index(label.split(":", 1)[0])


def _load_trec_raw():
    import urllib.request

    folder = os.path.join(CACHE, "trec")
    os.makedirs(folder, exist_ok=True)
    out = {}
    for split, url in TREC_URLS.items():
        path = os.path.join(folder, os.path.basename(url))
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
        with open(path, encoding="latin-1") as f:
            rows = [parse_trec_line(l) for l in f if l.strip()]
        out[split] = ([t for t, _ in rows], np.asarray([y for _, y in rows]))
    return out["train"], out["test"]


def _load_hf(name):
    from datasets import load_dataset  # lazy import: optional dependency

    hf_path, rev, tf, lf, tr_split, te_split, _ = _HF[name]
    ds = load_dataset(hf_path, revision=rev) if rev else load_dataset(hf_path)
    return ((list(ds[tr_split][tf]), np.asarray(ds[tr_split][lf])),
            (list(ds[te_split][tf]), np.asarray(ds[te_split][lf])))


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
    classes = _HF[name][-1]

    if local_dir:
        X_tr, y_tr = _read_tsv(os.path.join(local_dir, "train.tsv"))
        X_te, y_te = _read_tsv(os.path.join(local_dir, "test.tsv"))
        source = f"local:{local_dir}"
    else:
        try:
            (X_tr, y_tr), (X_te, y_te) = _load_hf(name)
            source = f"hf:{_HF[name][0]}"
        except Exception as e:  # noqa: BLE001 - fall back to the original files
            if name != "trec":
                raise
            print(f"[data] HuggingFace TREC failed ({type(e).__name__}); using the original files")
            (X_tr, y_tr), (X_te, y_te) = _load_trec_raw()
            source = "cogcomp:" + TREC_URLS["train"]

    return make_splits(
        name, "text", X_tr, y_tr, X_te, y_te,
        classes=classes, val_frac=val_frac, n_train=n_train, seed=seed,
        n_per_class=n_per_class, meta={"source": source},
    )
