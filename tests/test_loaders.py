"""Offline tests for the Phase 1 loaders (no downloads needed).

Run from the project folder:  python -m pytest -q tests
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import load_dataset, make_splits  # noqa: E402


def _rng_data(n=200, c=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 16)).astype(np.float32), rng.integers(0, c, size=n)


def test_split_sizes_and_disjoint():
    X, y = _rng_data()
    Xt, yt = _rng_data(50, seed=1)
    ds = make_splits("toy", "timeseries", X, y, Xt, yt, val_frac=0.2)
    assert len(ds.y_train) == 160 and len(ds.y_val) == 40 and len(ds.y_test) == 50
    tr = {tuple(r) for r in ds.X_train}
    va = {tuple(r) for r in ds.X_val}
    assert not tr & va, "train and val overlap"


def test_split_is_deterministic():
    X, y = _rng_data()
    a = make_splits("toy", "timeseries", X, y, X[:10], y[:10], seed=42)
    b = make_splits("toy", "timeseries", X, y, X[:10], y[:10], seed=42)
    c = make_splits("toy", "timeseries", X, y, X[:10], y[:10], seed=7)
    assert np.array_equal(a.X_train, b.X_train)
    assert not np.array_equal(a.X_train, c.X_train)


def test_n_train_subsample_is_stratified():
    X, y = _rng_data(1000, c=5)
    ds = make_splits("toy", "timeseries", X, y, X[:10], y[:10], n_train=100)
    assert len(ds.y_train) == 100
    _, counts = np.unique(ds.y_train, return_counts=True)
    assert counts.min() >= 15  # roughly 20 per class


def test_n_per_class_takes_exact_counts():
    X, y = _rng_data(600, c=6)
    ds = make_splits("toy", "text", list(map(str, range(600))), y,
                     ["x"] * 10, y[:10], n_per_class=10)
    _, counts = np.unique(ds.y_train, return_counts=True)
    assert len(counts) == 6 and (counts == 10).all()
    assert not set(ds.X_train) & set(ds.X_val)


def test_text_local_tsv(tmp_path):
    rows = [f"{i % 6}\tquestion number {i} about something" for i in range(120)]
    (tmp_path / "train.tsv").write_text("\n".join(rows))
    (tmp_path / "test.tsv").write_text("\n".join(rows[:30]))
    ds = load_dataset("trec", local_dir=str(tmp_path))
    assert ds.modality == "text" and ds.n_classes == 6
    assert isinstance(ds.X_train, list) and isinstance(ds.X_train[0], str)
    assert len(ds.y_train) + len(ds.y_val) == 120


def test_ucr_local_tsv_with_nan_and_label_encoding(tmp_path):
    rng = np.random.default_rng(0)
    d = tmp_path / "Toy"
    d.mkdir()
    for split, n in [("TRAIN", 40), ("TEST", 20)]:
        X = rng.normal(size=(n, 50))
        X[0, 10] = np.nan
        y = rng.choice([-1, 1], size=n)
        np.savetxt(d / f"Toy_{split}.tsv", np.column_stack([y, X]), delimiter="\t")
    ds = load_dataset("Toy", ucr_root=str(tmp_path))
    assert ds.X_train.dtype == np.float32 and not np.isnan(ds.X_train).any()
    assert set(np.unique(ds.y_train)) <= {0, 1}
    assert ds.classes == ["-1", "1"] and ds.meta["length"] == 50


def test_trec_falls_back_to_original_files(tmp_path, monkeypatch):
    """If HuggingFace fails, TREC is read from the original .label files."""
    from data import text

    trec_dir = tmp_path / "trec"
    trec_dir.mkdir()
    labels = ["ABBR:exp", "ENTY:animal", "DESC:def", "HUM:ind", "LOC:city", "NUM:count"]
    lines = [f"{labels[i % 6]} Question number {i} ?" for i in range(120)]
    (trec_dir / "train_5500.label").write_text("\n".join(lines), encoding="latin-1")
    (trec_dir / "TREC_10.label").write_text("\n".join(lines[:30]), encoding="latin-1")
    monkeypatch.setattr(text, "CACHE", str(tmp_path))

    def broken_hf(name):
        raise RuntimeError("Dataset scripts are no longer supported")

    monkeypatch.setattr(text, "_load_hf", broken_hf)
    ds = load_dataset("trec", n_per_class=5)
    assert ds.n_classes == 6 and len(ds.y_train) == 30 and len(ds.y_test) == 30
    assert ds.meta["source"].startswith("cogcomp:")
