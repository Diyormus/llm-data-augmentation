"""The augmentation spec: one JSON format for every augmentation strategy.

Baseline 1 is a spec with no ops, baseline 2 is a spec written from a paper
(``specs/paper/*.json``), and Phases 3-4 are specs written by an LLM. All of
them go through the same validation, so a bad LLM answer is rejected with a
readable error message that can be sent back to the LLM.

Example::

    {"name": "my_strategy", "modality": "timeseries", "mode": "offline",
     "n_aug_per_sample": 3, "compose": "sequential",
     "ops": [{"name": "window_warp", "p": 1.0,
              "params": {"window_ratio": 0.1, "scales": [0.5, 2.0]}}]}

Fields:
  mode      offline = generate n_aug_per_sample copies per training example once,
                      before training (originals are kept);
            online  = transform every example on the fly, every epoch
                      (image only; the usual way for image pipelines).
  compose   sequential = try every op in order, each with probability p;
            one_of     = pick ONE op per copy, weighted by p (EDA style).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .registry import get_op, list_ops

MAX_AUG_PER_SAMPLE = 32
MAX_OPS = 10


class OpSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    p: float = Field(1.0, ge=0.0, le=1.0)
    params: Dict[str, Any] = Field(default_factory=dict)


class AugSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")  # tolerate notes/source/etc.
    name: str = "unnamed"
    modality: Literal["text", "image", "timeseries"]
    mode: Literal["offline", "online"] = "offline"
    n_aug_per_sample: int = Field(1, ge=0, le=MAX_AUG_PER_SAMPLE)
    compose: Literal["sequential", "one_of"] = "sequential"
    ops: List[OpSpec] = Field(default_factory=list, max_length=MAX_OPS)
    source: Optional[str] = None
    notes: Optional[str] = None

    @property
    def is_empty(self) -> bool:
        return not self.ops or (self.mode == "offline" and self.n_aug_per_sample == 0)

    def canonical(self) -> dict:
        """The fields that change behaviour (not name/notes)."""
        return {
            "modality": self.modality, "mode": self.mode,
            "n_aug_per_sample": self.n_aug_per_sample, "compose": self.compose,
            "ops": [o.model_dump() for o in self.ops],
        }

    def hash(self) -> str:
        blob = json.dumps(self.canonical(), sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:10]


class SpecError(ValueError):
    """Raised with a list of human-readable problems."""

    def __init__(self, errors: List[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


def semantic_errors(spec: AugSpec) -> List[str]:
    errors = []
    if spec.mode == "online" and spec.modality != "image":
        errors.append("mode 'online' is only supported for images; use 'offline'")
    if spec.compose == "one_of" and spec.ops and sum(o.p for o in spec.ops) == 0:
        errors.append("compose 'one_of' needs at least one op with p > 0")
    for op in spec.ops:
        info = get_op(spec.modality, op.name)
        if info is None:
            names = [i.name for i in list_ops(spec.modality)]
            errors.append(f"unknown {spec.modality} op '{op.name}'; available: {names}")
            continue
        _, perrs = info.resolve(op.params)
        errors.extend(perrs)
    return errors


def parse_spec(obj: Union[str, Path, dict, AugSpec]) -> AugSpec:
    """Load from a path, JSON string or dict and fully validate it."""
    if isinstance(obj, AugSpec):
        spec = obj
    else:
        if isinstance(obj, Path) or (isinstance(obj, str) and not obj.lstrip().startswith("{")):
            obj = Path(obj).read_text(encoding="utf-8")
        if isinstance(obj, str):
            try:
                obj = json.loads(obj)
            except json.JSONDecodeError as e:
                raise SpecError([f"not valid JSON: {e}"]) from e
        try:
            spec = AugSpec.model_validate(obj)
        except ValidationError as e:
            raise SpecError([f"{'.'.join(map(str, err['loc']))}: {err['msg']}"
                             for err in e.errors()]) from e
    errs = semantic_errors(spec)
    if errs:
        raise SpecError(errs)
    return spec


def empty_spec(modality: str) -> AugSpec:
    """Baseline 1: no augmentation."""
    return AugSpec(name="none", modality=modality, n_aug_per_sample=0, ops=[])
