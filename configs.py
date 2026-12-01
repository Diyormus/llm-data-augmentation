"""Default experiment settings per dataset.

Every dataset runs in a LOW-DATA regime, so the no-augmentation baseline
leaves room for augmentation to help (the tutor's point about CIFAR-10):
  * TREC / SST-2: 10 examples per class (as in LMTransplant, 2025)
  * CIFAR-10:     100 images per class (1,000 of the 50,000)
  * UCR:          the official (already small) training sets; pick datasets
                  whose no-aug accuracy is well below 100%.

Any value can be overridden from the command line (see run.py --help).
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPER = ROOT / "specs" / "paper"

TEXT = dict(
    modality="text",
    load=dict(n_per_class=10),
    train=dict(model="modernbert", epochs=8, batch_size=8, lr=4e-5, weight_decay=0.01, max_len=64),
)

DATASETS = {
    "trec": dict(TEXT, paper_spec=PAPER / "trec_eda.json"),
    "sst2": dict(TEXT, paper_spec=PAPER / "sst2_eda.json"),
    "cifar10": dict(
        modality="image",
        load=dict(n_per_class=100),
        train=dict(model="wrn-16-4", epochs=100, batch_size=64, lr=0.05, weight_decay=5e-4,
                   eval_every=5, num_workers=2),
        paper_spec=PAPER / "cifar10_trivialaugment.json",
    ),
}

UCR_DEFAULT = dict(
    modality="timeseries",
    load=dict(),
    train=dict(model="resnet1d", epochs=150, batch_size=16, lr=1e-3, weight_decay=0.0),
    paper_spec=PAPER / "ucr_window_warp.json",
)


def get_config(dataset: str) -> dict:
    """Return a copy of the defaults for a dataset (any other name = UCR)."""
    import copy
    cfg = DATASETS.get(dataset.lower(), UCR_DEFAULT)
    return copy.deepcopy(cfg)
