# LLM-assisted generation of data augmentation pipelines (SYSTEMDS-3942)

Course project: compare **no augmentation**, **published augmentations** and
**LLM-generated augmentation strategies** on three datasets with different
modalities, under the same training setup and budget.

## Status

- [x] Phase 1: datasets, reference papers, loaders (see `datasets.md`)
- [x] Phase 2: augmentation engine, models, training pipeline, baseline runner
- [ ] Phase 3: LLM interface that writes augmentation specs (`llm/`, `run_llm.py`; code done, runs pending)
- [ ] Phase 4: self-correcting augmentation loop

## How it fits together

```
          spec (JSON)                      dataset name
   none | paper | LLM-written                  │
              │                                ▼
              ▼                     data/  load_dataset() ──► DatasetSplits
   augment/  parse_spec() ──► Augmenter           (train / val / test, low-data subsample)
              │  validates ops + params            │
              ▼                                    ▼
   models/   train_and_eval(ds, spec, config, seed)
              │  augments train only, trains, picks best epoch on VAL, scores TEST once
              ▼
   run.py    results/results.csv  +  results/runs/<run_id>.json  ──► summarize.py
```

Every augmentation strategy, whether baseline or LLM, is the same kind of
object: a JSON **spec**. Baseline 1 is an empty spec, baseline 2 is
`specs/paper/*.json`, and Phases 3–4 only have to produce new spec files.

## Layout

```
data/          loaders: TREC/SST-2, CIFAR-10, UCR -> DatasetSplits
augment/
  spec.py      spec schema (pydantic) + validation with readable errors
  registry.py  op registry; describe_ops() gives the catalogue for the LLM prompt
  engine.py    Augmenter: offline expansion or online per-sample transforms
  text_ops.py  EDA (synonym replace / insert / swap / delete) + char noise
  image_ops.py crop, flip, cutout, rotate, colour ops, noise, TrivialAugment
  ts_ops.py    jitter, scaling, magnitude/time warp, window slice/warp, permutation, ...
llm/
  client.py    OpenAI-compatible client (GWDG SAIA) + on-disk answer cache
  cards.py     dataset card for the prompt (training data only)
  prompt.py    system prompt, user prompt, JSON extraction, repair message
  propose.py   LLM spec with repair loop; random spec (control baseline)
models/
  networks.py  ResNet1D (time series), WideResNet (images)
  trainers.py  one train_and_eval() per modality (ModernBERT or TF-IDF for text)
configs.py     per-dataset defaults (low-data regimes, models, epochs)
run.py         one experiment; also importable: run_experiment(...)
run_llm.py     Phase 3: K LLM or random specs -> evaluate -> select on val
run_baselines.py  baseline 1 + 2 over datasets x seeds (restartable)
summarize.py   results.csv -> mean ± std table with gain vs. no augmentation
specs/paper/   baseline-2 specs from the reference papers
notebooks/     Colab notebook for the GPU runs
tests/         unit + end-to-end smoke tests (no downloads)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"
python -m pytest -q tests          # 29 tests, ~10 s, no downloads
```

## Running

```bash
# one run
python run.py --dataset PowerCons --mode none  --seed 0
python run.py --dataset PowerCons --mode paper --seed 0
python run.py --dataset trec --mode spec --spec my_spec.json --seed 0

# all baselines (restartable; skips finished runs)
python run_baselines.py --datasets PowerCons ECG5000 Strawberry --seeds 0 1 2
python run_baselines.py --datasets trec --seeds 0 1 2 3 4        # GPU
python run_baselines.py --datasets cifar10 --seeds 0 1 2         # GPU

python summarize.py --tag baselines --markdown
```

Useful flags: `--model tfidf` (CPU-only text check), `--n-per-class`,
`--epochs`, `--device cpu|cuda|mps`, `--ucr-root` (local UCR archive instead
of the aeon download). Text and images need a GPU: use
`notebooks/phase2_baselines_colab.ipynb`.

## Experimental protocol

- **Low-data regimes**, so the baseline leaves room for augmentation to help:
  TREC 10 examples/class, CIFAR-10 100 images/class, UCR official
  (small) training sets, choosing the datasets where no-augmentation accuracy
  is lowest.
- **Validation split** = stratified 20 % of the official training data
  (data seed 42). The best epoch is chosen on validation accuracy, with ties
  broken by validation loss. All LLM decisions are made on validation.
- **Test set**: used only to report the final numbers, never for decisions.
- **Same model, epochs and optimiser** in every mode; only the spec changes.
- **Seeds**: 3 per configuration (5 for TREC, which is noisy). Reported as
  mean ± std.

## Spec format

```json
{"name": "my_strategy", "modality": "timeseries", "mode": "offline",
 "n_aug_per_sample": 3, "compose": "sequential",
 "ops": [{"name": "window_warp", "p": 1.0,
          "params": {"window_ratio": 0.1, "scales": [0.5, 2.0]}}]}
```

- `mode`: `offline` adds `n_aug_per_sample` augmented copies per example before
  training (originals kept). `online` transforms images on the fly every epoch.
- `compose`: `sequential` applies each op with probability `p`. `one_of` picks
  one op per copy, weighted by `p`.
- `python -c "from augment import describe_ops; print(describe_ops('timeseries'))"`
  lists every op with its allowed parameter ranges.

## Phase 3: LLM-written specs

```bash
pip install openai
export GWDG_API_KEY=...                 # PowerShell: $env:GWDG_API_KEY="..."
python -m llm.client                    # list available models
export GWDG_MODEL=<model>               # keep it fixed for all reported runs

# K=5 LLM specs, 3 seeds each; selection on validation, test of the selected spec reported
python run_llm.py --dataset Strawberry --strategy llm --k 5 --seeds 0 1 2
# control: K=5 random specs from the same op space, same evaluation
python run_llm.py --dataset Strawberry --strategy random --k 5 --seeds 0 1 2
# ablation: no dataset name, description or examples in the prompt
python run_llm.py --dataset Strawberry --strategy llm --card blind
```

How it works:

1. `llm/cards.py` describes the dataset from the TRAINING split only (task text,
   class counts, examples or class-mean curves, classifier).
2. `llm/prompt.py` adds the spec format and `describe_ops()`, plus the fixed budget
   (same `mode` and `n_aug_per_sample` as baseline 2; `--free-budget` lifts this).
3. `llm/propose.py` parses the answer with `parse_spec()`. Invalid answers get the
   errors sent back, up to 3 repairs. The number of attempts is logged.
4. `run_llm.py` evaluates every candidate with the same seeds as the baselines,
   selects the best on validation and reports its test accuracy.

All LLM answers are cached in `results/llm_cache/` (keyed by model, temperature,
messages, sample), so reruns are reproducible and free (`--offline` forces this).
