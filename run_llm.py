"""Phase 3: generate K augmentation specs (LLM or random), evaluate them, pick the best.

    # K=5 LLM specs for Strawberry, each trained with 3 seeds
    python run_llm.py --dataset Strawberry --strategy llm --k 5 --seeds 0 1 2

    # the control: K=5 random specs from the same op space, same evaluation
    python run_llm.py --dataset Strawberry --strategy random --k 5 --seeds 0 1 2

    # ablation: LLM without dataset name, description and examples
    python run_llm.py --dataset Strawberry --strategy llm --card blind

    # only write the specs (no training), e.g. to inspect them first
    python run_llm.py --dataset Strawberry --strategy llm --no-eval

Selection uses VALIDATION accuracy only; the test accuracy of the selected spec is
what goes into the results table. Every strategy gets the same budget as baseline 2
(same mode and n_aug_per_sample), unless --free-budget is given.

Outputs:
  specs/llm/<dataset>/<strategy>_<i>.json     the specs
  results/phase3/<dataset>_<strategy>_<card>_<i>.log.json   LLM conversation per spec
  results/phase3/<dataset>_<strategy>_<card>.json            summary + selected spec
  results/results.csv, results/runs/                         one row per training run
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from augment import parse_spec
from configs import ROOT, get_config
from llm import LLMClient, build_messages, dataset_card, llm_spec, random_spec
from run import add_common_args, build_overrides, get_data, run_experiment

PHASE3 = ROOT / "results" / "phase3"


def budget_constraints(cfg: dict) -> dict:
    paper = parse_spec(cfg["paper_spec"])
    c = {"mode": paper.mode}
    if paper.mode == "offline":
        c["n_aug_per_sample"] = paper.n_aug_per_sample
    return c


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--strategy", choices=["llm", "random"], default="llm")
    p.add_argument("--k", type=int, default=5, help="number of candidate specs")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--card", choices=["full", "blind"], default="full")
    p.add_argument("--llm-model", help="default: $GWDG_MODEL or llm.client.DEFAULT_MODEL")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--offline", action="store_true", help="use cached LLM answers only")
    p.add_argument("--free-budget", action="store_true", help="let the LLM choose mode/n_aug")
    p.add_argument("--no-eval", action="store_true", help="only generate and save the specs")
    add_common_args(p)
    args = p.parse_args()

    cfg = get_config(args.dataset)
    load, train = build_overrides(args)
    ds = get_data(args.dataset, {**cfg["load"], **load, "seed": args.data_seed})
    constraints = {} if args.free_budget else budget_constraints(cfg)
    label = f"{args.dataset}_{args.strategy}_{args.card}"
    spec_dir = ROOT / "specs" / "llm" / args.dataset
    spec_dir.mkdir(parents=True, exist_ok=True)
    PHASE3.mkdir(parents=True, exist_ok=True)

    candidates = []
    if args.strategy == "llm":
        client = LLMClient(model=args.llm_model, temperature=args.temperature, offline=args.offline)
        card = dataset_card(ds, {**cfg["train"], **train}, detail=args.card)
        messages = build_messages(card, ds.modality, constraints)
        print(f"--- prompt ({client.model}) ---\n{messages[1]['content']}\n---")
    for i in range(args.k):
        if args.strategy == "llm":
            spec, log = llm_spec(client, messages, sample=i, constraints=constraints)
            log_path = PHASE3 / f"{label}_{i}.log.json"
            log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
            if spec is None:
                print(f"[{i}] no valid spec after {log['attempts']} attempts; see {log_path.name}")
                continue
            print(f"[{i}] valid after {log['attempts']} attempt(s): {spec.name}")
        else:
            spec, log = random_spec(ds.modality, seed=1000 + i, constraints=constraints), {"attempts": 0}
        path = spec_dir / f"{args.strategy}_{args.card}_{i}.json"
        path.write_text(json.dumps(spec.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
        candidates.append({"i": i, "spec": spec, "path": str(path.relative_to(ROOT)),
                           "attempts": log["attempts"]})
    if args.no_eval or not candidates:
        return

    mode = "llm" if args.strategy == "llm" else "spec"
    for c in candidates:
        recs = [run_experiment(args.dataset, mode=mode, spec=c["spec"], seed=s,
                               data_seed=args.data_seed, load_overrides=load,
                               train_overrides=train, data=ds, results_dir=args.results_dir,
                               tag=f"phase3-{label}")
                for s in args.seeds]
        c["val"] = [r["val_acc"] for r in recs]
        c["test"] = [r["test_acc"] for r in recs]
        print(f"[{c['i']}] {c['spec'].name}: val {100 * np.mean(c['val']):.2f} "
              f"test {100 * np.mean(c['test']):.2f}")

    # select on validation, report test
    best = max(candidates, key=lambda c: np.mean(c["val"]))
    summary = {
        "dataset": args.dataset, "strategy": args.strategy, "card": args.card,
        "llm_model": client.model if args.strategy == "llm" else None,
        "temperature": args.temperature if args.strategy == "llm" else None,
        "constraints": constraints, "seeds": args.seeds,
        "candidates": [{k: v for k, v in c.items() if k != "spec"} for c in candidates],
        "selected": best["i"], "selected_spec": best["spec"].model_dump(),
        "selected_val_mean": float(np.mean(best["val"])),
        "selected_test_mean": float(np.mean(best["test"])),
        "selected_test_std": float(np.std(best["test"])),
    }
    out = PHASE3 / f"{label}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"selected [{best['i']}] {best['spec'].name}: test "
          f"{100 * summary['selected_test_mean']:.2f} ± {100 * summary['selected_test_std']:.2f}"
          f"  -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
