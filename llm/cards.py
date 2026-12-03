"""Dataset cards: what the LLM is told about a dataset.

A card is plain text built from (1) a short human-written description of the
task and (2) statistics computed from the TRAINING split only. Validation and
test data never go into a prompt.

``detail="blind"`` leaves out the description and the examples. Comparing
blind vs. full cards shows whether the LLM's domain knowledge matters.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

# Short task descriptions. UCR texts are paraphrased from the UCR archive
# descriptions (timeseriesclassification.com); check them there before the report.
DESCRIPTIONS = {
    "trec": ("Question classification (TREC). Each example is an English question; the label "
             "is the type of answer it asks for (abbreviation, description, entity, human, "
             "location, numeric value)."),
    "sst2": "Sentiment of single sentences from movie reviews: negative or positive.",
    "cifar10": ("CIFAR-10: 32x32 colour photos of everyday objects in 10 classes (airplane, "
                "automobile, bird, cat, deer, dog, frog, horse, ship, truck)."),
    "strawberry": ("Strawberry (UCR): infrared spectra (FTIR spectroscopy) of fruit purees. "
                   "The x-axis is wavenumber, not time. Two classes: strawberry puree vs. "
                   "non-strawberry puree."),
    "gunpointagespan": ("GunPointAgeSpan (UCR): x-coordinate of an actor's hand over time while "
                        "either drawing a replica gun from a holster and pointing it, or pointing "
                        "with the index finger only. Classes: Gun vs. Point. Recorded with the same "
                        "actors in 2003 and 2018."),
    "powercons": ("PowerCons (UCR): electric power consumption of one household over one day, "
                  "sampled every 10 minutes. Classes: warm season vs. cold season."),
}


def _class_counts(ds) -> str:
    counts = Counter(np.asarray(ds.y_train).tolist())
    return ", ".join(f"{ds.classes[c]}: {n}" for c, n in sorted(counts.items()))


def _text_examples(ds, per_class: int) -> str:
    lines, seen = [], Counter()
    for x, y in zip(ds.X_train, ds.y_train):
        if seen[y] < per_class:
            seen[y] += 1
            lines.append(f'  [{ds.classes[y]}] "{x}"')
    return "\n".join(lines)


def _ts_stats(ds, points: int = 12) -> str:
    X = np.asarray(ds.X_train, dtype=float)
    lines = [f"series length: {X.shape[1]}, value range [{X.min():.2f}, {X.max():.2f}], "
             f"mean {X.mean():.2f}, std {X.std():.2f}",
             f"class-mean curves, downsampled to {points} points:"]
    idx = np.linspace(0, X.shape[1] - 1, points).round().astype(int)
    for c in np.unique(ds.y_train):
        curve = X[ds.y_train == c].mean(axis=0)[idx]
        lines.append(f"  {ds.classes[c]}: " + " ".join(f"{v:.2f}" for v in curve))
    return "\n".join(lines)


def dataset_card(ds, train_cfg: dict, detail: str = "full", examples_per_class: int = 2) -> str:
    """Plain-text description of a DatasetSplits object for the prompt."""
    lines = [f"Dataset: {ds.name}" if detail == "full" else "Dataset: (name hidden)",
             f"Modality: {ds.modality}",
             f"Number of classes: {ds.n_classes}",
             f"Training examples per class: {_class_counts(ds)}",
             f"Classifier: {train_cfg.get('model')}, trained for {train_cfg.get('epochs')} epochs"]
    if detail == "full":
        desc = DESCRIPTIONS.get(ds.name.lower())
        if desc:
            lines.insert(1, f"Task: {desc}")
        if ds.modality == "text":
            lines.append("Training examples:\n" + _text_examples(ds, examples_per_class))
        elif ds.modality == "timeseries":
            lines.append(_ts_stats(ds))
    if ds.modality == "image":
        lines.append(f"Image shape: {tuple(np.asarray(ds.X_train).shape[1:])} (uint8 RGB)")
    return "\n".join(lines)
