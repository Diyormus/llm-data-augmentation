"""Prompt construction and answer parsing for spec generation."""
from __future__ import annotations

import json
import re
from typing import List

from augment import describe_ops

SYSTEM = """You are an expert in machine learning and data augmentation.
You design data augmentation pipelines for a classification task.

You answer with ONE augmentation spec as a JSON object, in a ```json code block. Format:
{
  "name": "<short name>",
  "modality": "<text | image | timeseries>",
  "mode": "<offline | online>",
  "n_aug_per_sample": <int>,
  "compose": "<sequential | one_of>",
  "ops": [{"name": "<op>", "p": <probability 0..1>, "params": {<param>: <value>}}],
  "notes": "<2-4 sentences: why these ops and values suit THIS dataset>"
}

Meaning of the fields:
- mode "offline": before training, create n_aug_per_sample augmented copies of every
  training example (the originals are kept). mode "online": transform every image anew in
  every epoch (images only).
- compose "sequential": apply the ops in order, each with probability p.
  compose "one_of": per augmented copy, pick ONE op at random, weighted by p.
- Use only the ops and parameters listed below, with values inside the given ranges.
- An augmentation must keep the class label correct. Avoid transformations that could
  change the class or create unrealistic examples for this dataset."""


def user_message(card: str, modality: str, constraints: dict) -> str:
    rules = []
    if "mode" in constraints:
        rules.append(f'- "mode" must be "{constraints["mode"]}".')
    if "n_aug_per_sample" in constraints:
        rules.append(f'- "n_aug_per_sample" must be {constraints["n_aug_per_sample"]}.')
    rules_text = "\nFixed settings (same budget as the baselines):\n" + "\n".join(rules) if rules else ""
    return (f"{card}\n\nAvailable {modality} ops:\n{describe_ops(modality)}\n{rules_text}\n\n"
            "Design the augmentation pipeline that you expect to give the highest test accuracy "
            "for this dataset and classifier. Answer with the JSON spec only.")


def build_messages(card: str, modality: str, constraints: dict) -> List[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message(card, modality, constraints)}]


def repair_message(error: Exception) -> str:
    problems = getattr(error, "errors", None) or [str(error)]
    return ("Your spec was rejected:\n" + "\n".join(f"- {p}" for p in problems)
            + "\nFix these problems and answer with the corrected JSON spec only.")


def extract_json(text: str) -> dict:
    """Get the JSON object from an answer: a ```json block, else the outermost {...}."""
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    if not candidate:
        raise ValueError("no JSON object found in the answer")
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as e:
        raise ValueError(f"answer is not valid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise ValueError("the JSON must be an object")
    return obj
