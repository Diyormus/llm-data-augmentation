"""Turn results/results.csv into the comparison table.

    python summarize.py                       # all runs
    python summarize.py --tag baselines       # only runs with that tag
    python summarize.py --markdown > results/baselines.md

For every dataset and augmentation strategy it shows mean +- std of test
and validation accuracy over seeds, and the gain over "none" (baseline 1).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from configs import ROOT


def summarize(csv_path, tag=None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if tag:
        df = df[df["tag"] == tag]
    g = df.groupby(["dataset", "mode", "spec_name", "spec_hash"])
    out = g.agg(seeds=("seed", "nunique"), test_mean=("test_acc", "mean"), test_std=("test_acc", "std"),
                val_mean=("val_acc", "mean"), val_std=("val_acc", "std"),
                n_train=("n_train_orig", "first"), n_aug=("n_train_aug", "first"),
                minutes=("train_seconds", lambda s: s.mean() / 60)).reset_index()
    base = out[out["mode"] == "none"].set_index("dataset")["test_mean"]
    out["gain_vs_none"] = out.apply(lambda r: r["test_mean"] - base.get(r["dataset"], float("nan")), axis=1)
    order = {"none": 0, "paper": 1, "spec": 2, "llm": 2}
    out["_o"] = out["mode"].map(order).fillna(3)
    return out.sort_values(["dataset", "_o", "test_mean"]).drop(columns="_o")


def to_markdown(df: pd.DataFrame) -> str:
    pct = lambda m, s: f"{100 * m:.2f} ± {100 * (0 if pd.isna(s) else s):.2f}"
    rows = ["| dataset | mode | strategy | seeds | test acc (%) | val acc (%) | gain vs none (pts) |",
            "|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        gain = "" if r["mode"] == "none" or pd.isna(r["gain_vs_none"]) else f"{100 * r['gain_vs_none']:+.2f}"
        rows.append(f"| {r['dataset']} | {r['mode']} | {r['spec_name']} | {r['seeds']} | "
                    f"{pct(r['test_mean'], r['test_std'])} | {pct(r['val_mean'], r['val_std'])} | {gain} |")
    return "\n".join(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(ROOT / "results" / "results.csv"))
    p.add_argument("--tag")
    p.add_argument("--markdown", action="store_true")
    a = p.parse_args()
    df = summarize(a.csv, a.tag)
    print(to_markdown(df) if a.markdown else df.to_string(index=False))


if __name__ == "__main__":
    main()
