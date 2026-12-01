"""Phase 2: run baseline 1 (none) and baseline 2 (paper) for several seeds.

    # time series (CPU is fine)
    python run_baselines.py --datasets Strawberry ECG5000 PowerCons --seeds 0 1 2 \
        --ucr-root data/UCRArchive_2018

    # text and images (use a GPU, e.g. Colab)
    python run_baselines.py --datasets trec --seeds 0 1 2 3 4
    python run_baselines.py --datasets cifar10 --seeds 0 1 2

Finishes by printing the summary table (also saved to results/baselines.md).
Already finished (dataset, mode, seed) combinations with the same tag are
skipped, so you can stop and restart it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from run import add_common_args, build_overrides, run_experiment
from summarize import summarize, to_markdown


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--modes", nargs="+", default=["none", "paper"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    add_common_args(p)
    p.set_defaults(tag="baselines")
    args = p.parse_args()
    load, train = build_overrides(args)
    results_dir = Path(args.results_dir)
    csv_path = results_dir / "results.csv"

    done = set()
    if csv_path.exists():
        prev = pd.read_csv(csv_path)
        prev = prev[prev["tag"] == args.tag]
        done = set(zip(prev["dataset"], prev["mode"], prev["seed"]))

    for ds in args.datasets:
        for mode in args.modes:
            for seed in args.seeds:
                if (ds, mode, seed) in done:
                    print(f"skip {ds} {mode} seed {seed} (already in results.csv)")
                    continue
                rec = run_experiment(ds, mode, seed=seed, data_seed=args.data_seed,
                                     load_overrides=load, train_overrides=train,
                                     results_dir=results_dir, tag=args.tag)
                print(f"{ds:>14} | {mode:5} | seed {seed} | val {rec['val_acc']:.4f} | "
                      f"test {rec['test_acc']:.4f} | {rec['train_seconds']}s", flush=True)

    table = to_markdown(summarize(csv_path, args.tag))
    (results_dir / "baselines.md").write_text(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
