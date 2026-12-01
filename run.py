"""Run one experiment: dataset x augmentation mode x seed.

Examples
--------
    # baseline 1 (no augmentation) and baseline 2 (paper augmentation)
    python run.py --dataset Strawberry --mode none  --seed 0 --ucr-root data/UCRArchive_2018
    python run.py --dataset Strawberry --mode paper --seed 0 --ucr-root data/UCRArchive_2018

    # any spec file, e.g. one written by the LLM in Phase 3
    python run.py --dataset trec --mode spec --spec specs/llm/trec_round1.json --seed 0

    # cheap CPU check of the text pipeline (TF-IDF instead of ModernBERT)
    python run.py --dataset trec --mode paper --model tfidf

Every run appends one row to results/results.csv and writes the full record
(spec, config, metrics, validation confusion matrix, training curve) to
results/runs/<run_id>.json.

From Python (Phases 3-4 use this):
    from run import run_experiment
    rec = run_experiment("Strawberry", mode="spec", spec=my_spec_dict, seed=0)
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Optional, Union

from augment import AugSpec, empty_spec, parse_spec
from configs import ROOT, get_config
from data import load_dataset
from models import TrainConfig, train_and_eval

RESULTS = ROOT / "results"
CSV_FIELDS = ["run_id", "timestamp", "dataset", "modality", "mode", "spec_name", "spec_hash",
              "seed", "data_seed", "model", "epochs", "n_train_orig", "n_train_aug",
              "val_acc", "val_f1", "test_acc", "test_f1", "best_epoch", "train_seconds", "tag"]

_DATA_CACHE = {}


def resolve_spec(mode: str, cfg: dict, spec=None) -> AugSpec:
    if mode == "none":
        return empty_spec(cfg["modality"])
    if mode == "paper":
        return parse_spec(cfg["paper_spec"])
    if mode in ("spec", "llm"):
        if spec is None:
            raise ValueError("--mode spec/llm needs --spec")
        s = parse_spec(spec)
        if s.modality != cfg["modality"]:
            raise ValueError(f"spec is for {s.modality}, dataset is {cfg['modality']}")
        return s
    raise ValueError(f"unknown mode {mode!r}")


def get_data(dataset: str, load_kwargs: dict, data=None):
    if data is not None:
        return data
    key = (dataset, json.dumps(load_kwargs, sort_keys=True, default=str))
    if key not in _DATA_CACHE:
        _DATA_CACHE[key] = load_dataset(dataset, **load_kwargs)
    return _DATA_CACHE[key]


def run_experiment(
    dataset: str,
    mode: str = "none",
    spec: Union[None, str, Path, dict, AugSpec] = None,
    seed: int = 0,
    data_seed: int = 42,
    load_overrides: Optional[dict] = None,
    train_overrides: Optional[dict] = None,
    data=None,
    results_dir: Union[str, Path] = RESULTS,
    tag: str = "",
    log: bool = True,
) -> dict:
    """Train + evaluate once and log the result. Returns the full run record."""
    cfg = get_config(dataset)
    if data is not None:
        cfg["modality"] = data.modality
    load_kwargs = {**cfg["load"], **(load_overrides or {}), "seed": data_seed}
    tcfg = TrainConfig(**{**cfg["train"], **(train_overrides or {})})
    aug_spec = resolve_spec(mode, cfg, spec)
    ds = get_data(dataset, load_kwargs, data)

    out = train_and_eval(ds, aug_spec, tcfg, seed=seed)
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{dataset}_{mode}_{aug_spec.hash()}_s{seed}"
    record = {
        "run_id": run_id, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": dataset, "modality": ds.modality, "mode": mode,
        "spec_name": aug_spec.name, "spec_hash": aug_spec.hash(), "spec": aug_spec.model_dump(),
        "seed": seed, "data_seed": data_seed, "model": tcfg.model, "epochs": tcfg.epochs,
        "train_config": tcfg.to_dict(), "load": {k: str(v) for k, v in load_kwargs.items()},
        "classes": ds.classes, "tag": tag, **out,
    }
    if log:
        _log(record, Path(results_dir))
    return record


def _log(rec: dict, results_dir: Path):
    (results_dir / "runs").mkdir(parents=True, exist_ok=True)
    (results_dir / "runs" / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2))
    csv_path = results_dir / "results.csv"
    new = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()})


def build_overrides(args):
    load, train = {}, {}
    if args.ucr_root:
        load["ucr_root"] = args.ucr_root
    if args.text_dir:
        load["local_dir"] = args.text_dir
    if args.n_per_class is not None:
        load["n_per_class"], load["n_train"] = args.n_per_class, None
    if args.n_train is not None:
        load["n_train"], load["n_per_class"] = args.n_train, None
    for k in ["model", "epochs", "batch_size", "lr", "device"]:
        v = getattr(args, k)
        if v is not None:
            train[k] = v
    return load, train


def add_common_args(p: argparse.ArgumentParser):
    p.add_argument("--ucr-root", help="folder with the extracted UCRArchive_2018 (else aeon download)")
    p.add_argument("--text-dir", help="folder with train.tsv/test.tsv (else HuggingFace download)")
    p.add_argument("--n-per-class", type=int, help="override examples per class")
    p.add_argument("--n-train", type=int, help="override total training size (stratified)")
    p.add_argument("--data-seed", type=int, default=42, help="seed for the train/val split + subsample")
    p.add_argument("--model", help="e.g. modernbert | tfidf | wrn-16-4 | wrn-40-2")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--device", help="auto | cpu | cuda | mps")
    p.add_argument("--results-dir", default=str(RESULTS))
    p.add_argument("--tag", default="")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="trec | sst2 | cifar10 | <UCR name>")
    p.add_argument("--mode", default="none", choices=["none", "paper", "spec", "llm"])
    p.add_argument("--spec", help="spec JSON path (for --mode spec/llm)")
    p.add_argument("--seed", type=int, default=0)
    add_common_args(p)
    args = p.parse_args()
    load, train = build_overrides(args)
    rec = run_experiment(args.dataset, args.mode, args.spec, args.seed, args.data_seed,
                         load, train, results_dir=args.results_dir, tag=args.tag)
    print(f"{rec['dataset']} | {rec['mode']} ({rec['spec_name']}) | seed {rec['seed']} | "
          f"val {rec['val_acc']:.4f} | test {rec['test_acc']:.4f} | "
          f"train n={rec['n_train_orig']}->{rec['n_train_aug']} | {rec['train_seconds']}s")


if __name__ == "__main__":
    main()
