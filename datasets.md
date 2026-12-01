# Phase 1: datasets and papers

| | TREC | CIFAR-10 | UCR (3 datasets) |
|---|---|---|---|
| Modality | text | image | univariate time series |
| Size | ~5.5k train / 500 test, 6 classes | 50k train / 10k test, 10 classes | varies (shortlist below) |
| Source | HF `CogComp/trec` | `torchvision.datasets.CIFAR10` | UCR 2018 archive / `aeon` |
| Paper | Wang et al. 2025, LMTransplant (arXiv:2508.14723) | Müller & Hutter, TrivialAugment, ICCV 2021 | Gao et al., JAIR 2025 (arXiv:2310.10060) |
| Baseline-2 spec | `specs/paper/trec_eda.json` | `specs/paper/cifar10_trivialaugment.json` | `specs/paper/ucr_window_warp.json` |

## Text: TREC (backup SST-2)

Setup in the paper: 10 examples per class, 3 augmented samples per example, ModernBERT-base classifier, 10 repeats.
Accuracy (%):

| | TREC | SST-2 |
|---|---|---|
| no augmentation | 50.80 | 52.34 |
| EDA | 53.50 | 56.78 |
| back-translation | 56.52 | 60.09 |
| AugGPT | 58.94 | 61.11 |
| LLM2LLM (ACL 2024) | 56.58 | 63.90 |
| LMTransplant | 60.94 | 66.21 |

Baseline 2 = EDA (synonym replacement, random insertion, swap, deletion). The variance is large (about ±7–10 on TREC), so we use several seeds. Loader: `load_dataset("trec", n_per_class=10)`.

## Image: CIFAR-10

TrivialAugment applies one random op per image at a random strength (0–30), with nothing to tune. In torchvision it is `TrivialAugmentWide`.
Test accuracy (%), "default" = crop + flip:

| | default | AutoAugment | RandAugment | TrivialAugment |
|---|---|---|---|---|
| WRN-40-2 | 96.16 | 96.3 | – | 96.32 |
| WRN-28-10 | 97.03 | 97.4 | 97.3 | 97.46 |

Our setting (after tutor feedback that full CIFAR-10 leaves little room for augmentation): **100 images per class** (1,000 in total), WRN-16-4, 100 epochs. In this low-data regime the no-augmentation baseline is far from the ceiling. We report differences between modes, and measure baseline 1 (no augmentation) ourselves.

## Time series: UCR

About 20 methods on 15 UCR datasets, ResNet + LSTM, training set grown to 4x, 10k iterations, Adam with lr 1e-3. Average accuracy (%):

| | ResNet | LSTM |
|---|---|---|
| none | 84.98 | 82.41 |
| RGWs | 85.69 | 83.42 |
| window warping | 85.55 | 82.71 |
| random permutation | 85.44 | 83.61 |
| jitter | 83.95 | 78.23 |
| rotation | 80.21 | 76.61 |

Baseline 2 = window warping. Shortlist (all from the paper's 15): Strawberry, ECG5000, GunPointAgeSpan, CBF, PowerCons. We run baseline 1 on all five and keep the **3 with the lowest accuracy**, so augmentation has room to help.

## Split protocol

1. The official test split is used once, at the end.
2. Validation = a stratified 20% of train, seed 42.
3. Low-data subsample with `n_per_class`: 10 for TREC, 100 for CIFAR-10; UCR uses the official training sets.
4. Best epoch chosen on validation accuracy (ties broken by validation loss).
5. 3 seeds per configuration (5 for TREC); same model and epochs across modes.

## Sources

- LMTransplant: https://arxiv.org/abs/2508.14723
- LLM2LLM: https://arxiv.org/abs/2403.15042
- TrivialAugment: https://openaccess.thecvf.com/content/ICCV2021/papers/Muller_TrivialAugment_Tuning-Free_Yet_State-of-the-Art_Data_Augmentation_ICCV_2021_paper.pdf
- Gao et al.: https://arxiv.org/abs/2310.10060
