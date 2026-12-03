"""Get specs: from the LLM (with a repair loop) or at random (control baseline)."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from augment import AugSpec, SpecError, list_ops, parse_spec

from .client import LLMClient
from .prompt import extract_json, repair_message


def apply_constraints(obj: dict, constraints: dict) -> dict:
    """Force fixed fields (mode, n_aug_per_sample) so all strategies share one budget."""
    return {**obj, **constraints}


def llm_spec(client: LLMClient, messages: list, sample: int = 0, constraints: Optional[dict] = None,
             max_repairs: int = 3) -> Tuple[Optional[AugSpec], dict]:
    """Ask the LLM for a spec; invalid answers get the errors sent back.
    Returns (spec or None, log with conversation and attempts)."""
    convo = list(messages)
    errors = []
    for attempt in range(1, max_repairs + 2):
        answer = client.chat(convo, sample=sample)
        convo.append({"role": "assistant", "content": answer})
        try:
            spec = parse_spec(apply_constraints(extract_json(answer), constraints or {}))
            return spec, {"attempts": attempt, "errors": errors, "conversation": convo}
        except (SpecError, ValueError) as e:
            errors.append(str(e))
            convo.append({"role": "user", "content": repair_message(e)})
    return None, {"attempts": max_repairs + 1, "errors": errors, "conversation": convo}


def _sample_param(p, rng):
    if p.low is None or p.high is None:
        return p.default
    if p.type == "int":
        return int(rng.integers(int(p.low), int(p.high) + 1))
    if p.type == "floatlist":
        return sorted(round(float(v), 3) for v in rng.uniform(p.low, p.high, size=2))
    return round(float(rng.uniform(p.low, p.high)), 3)


def random_spec(modality: str, seed: int, constraints: Optional[dict] = None,
                max_ops: int = 3) -> AugSpec:
    """Random spec from the same op space the LLM sees (control baseline)."""
    rng = np.random.default_rng(seed)
    ops = list_ops(modality)
    chosen = rng.choice(len(ops), size=int(rng.integers(1, max_ops + 1)), replace=False)
    compose = str(rng.choice(["sequential", "one_of"]))
    obj = {
        "name": f"random_{modality}_{seed}",
        "modality": modality,
        "mode": "online" if modality == "image" else "offline",
        "n_aug_per_sample": 3,
        "compose": compose,
        "ops": [{"name": ops[i].name,
                 "p": 1.0 if compose == "one_of" else round(float(rng.uniform(0.3, 1.0)), 2),
                 "params": {k: _sample_param(p, rng) for k, p in ops[i].params.items()}}
                for i in chosen],
    }
    return parse_spec(apply_constraints(obj, constraints or {}))
