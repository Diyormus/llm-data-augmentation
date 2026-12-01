"""End-to-end smoke tests: tiny synthetic data, a few epochs, all three modalities.

These check that data -> augmentation -> training -> logging works, not that
the models are good. Takes about a minute on a laptop CPU.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("torch")

from data import make_splits  # noqa: E402
from run import run_experiment  # noqa: E402

RNG = np.random.default_rng(0)


def _ts(n):
    y = RNG.integers(0, 3, n)
    t = np.linspace(0, 1, 64)
    X = np.stack([np.sin(2 * np.pi * (2 + c) * t) + 0.3 * RNG.normal(size=64) for c in y])
    return X.astype(np.float32), y


def _img(n):
    y = RNG.integers(0, 3, n)
    X = (RNG.random((n, 32, 32, 3)) * 60).astype(np.uint8)
    X[np.arange(n), :, :, y] += 150
    return X, y


def _txt(n):
    words = [["cat", "dog", "bird"], ["paris", "rome", "oslo"], ["one", "two", "ten"]]
    y = RNG.integers(0, 3, n)
    return [f"the word is {RNG.choice(words[c])} today" for c in y], y


@pytest.mark.parametrize("modality,maker,dataset,train", [
    ("timeseries", _ts, "SyntheticUCR", dict(epochs=2, batch_size=16)),
    ("image", _img, "cifar10", dict(model="wrn-10-1", epochs=2, batch_size=16, num_workers=0)),
    ("text", _txt, "trec", dict(model="tfidf")),
])
@pytest.mark.parametrize("mode", ["none", "paper"])
def test_run_experiment_logs_a_row(tmp_path, modality, maker, dataset, train, mode):
    Xtr, ytr = maker(120)
    Xte, yte = maker(30)
    ds = make_splits("toy", modality, Xtr, ytr, Xte, yte, n_per_class=10)
    rec = run_experiment(dataset, mode, data=ds, train_overrides=train, results_dir=tmp_path)
    assert 0.0 <= rec["test_acc"] <= 1.0 and 0.0 <= rec["val_acc"] <= 1.0
    assert rec["n_train_orig"] == 30
    assert len(rec["val_confusion"]) == 3
    df = pd.read_csv(tmp_path / "results.csv")
    assert len(df) == 1 and df.loc[0, "mode"] == mode
    assert (tmp_path / "runs" / f"{rec['run_id']}.json").exists()


def test_spec_mode_accepts_a_dict(tmp_path):
    Xtr, ytr = _ts(60)
    ds = make_splits("toy", "timeseries", Xtr, ytr, *_ts(20), n_per_class=5)
    spec = {"name": "llm_try", "modality": "timeseries", "n_aug_per_sample": 2,
            "ops": [{"name": "jitter", "params": {"sigma": 0.05}}]}
    rec = run_experiment("SyntheticUCR", "spec", spec=spec, data=ds,
                         train_overrides=dict(epochs=1), results_dir=tmp_path)
    assert rec["spec_name"] == "llm_try" and rec["n_train_aug"] == 45


def test_image_dataset_is_picklable_for_macos_workers():
    """macOS DataLoader workers use 'spawn', which pickles the dataset."""
    import pickle
    from augment import Augmenter
    from configs import PAPER
    from models.trainers import ImageSet

    X, y = _img(4)
    ds = ImageSet(X, y, Augmenter(PAPER / "cifar10_trivialaugment.json", seed=0))
    clone = pickle.loads(pickle.dumps(ds))
    x, label = clone[0]
    assert tuple(x.shape) == (3, 32, 32) and label == int(y[0])
