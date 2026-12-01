"""Registry of augmentation operations, one namespace per modality.

Every op is a plain function ``fn(x, rng, **params) -> x_aug`` that works on
ONE sample:
  * text        -> ``str``
  * image       -> ``np.ndarray`` uint8 of shape (H, W, 3)
  * timeseries  -> ``np.ndarray`` float32 of shape (L,)

Ops declare their parameters with types and allowed ranges. The registry
uses this to (a) validate specs, including the ones an LLM writes in
Phase 3, and (b) produce a plain-text catalogue for the LLM prompt
(``describe_ops``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

MODALITIES = ("text", "image", "timeseries")


@dataclass
class Param:
    type: str  # "float" | "int" | "floatlist"
    default: Any
    low: Optional[float] = None
    high: Optional[float] = None
    help: str = ""

    def check(self, name: str, value: Any) -> Optional[str]:
        if self.type == "floatlist":
            if not isinstance(value, (list, tuple)) or not value:
                return f"{name} must be a non-empty list of numbers"
            vals = value
        else:
            vals = [value]
        for v in vals:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return f"{name} must be numeric, got {v!r}"
            if self.type == "int" and float(v) != int(v):
                return f"{name} must be an integer, got {v!r}"
            if self.low is not None and v < self.low:
                return f"{name}={v} is below the minimum {self.low}"
            if self.high is not None and v > self.high:
                return f"{name}={v} is above the maximum {self.high}"
        return None

    def describe(self) -> str:
        rng = ""
        if self.low is not None or self.high is not None:
            rng = f" in [{self.low}, {self.high}]"
        return f"{self.type}{rng}, default {self.default}" + (f" ({self.help})" if self.help else "")


@dataclass
class OpInfo:
    name: str
    modality: str
    fn: Callable
    params: Dict[str, Param] = field(default_factory=dict)
    description: str = ""

    def resolve(self, given: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
        """Fill defaults and validate. Returns (params, errors)."""
        errors = []
        unknown = set(given) - set(self.params)
        if unknown:
            errors.append(f"op '{self.name}': unknown parameter(s) {sorted(unknown)}; "
                          f"allowed: {sorted(self.params)}")
        out = {}
        for pname, p in self.params.items():
            val = given.get(pname, p.default)
            err = p.check(pname, val)
            if err:
                errors.append(f"op '{self.name}': {err}")
            out[pname] = int(val) if p.type == "int" and not err else val
        return out, errors


_REGISTRY: Dict[Tuple[str, str], OpInfo] = {}


def register(modality: str, name: str, description: str = "", **params: Param):
    """Decorator: ``@register("timeseries", "jitter", "...", sigma=Param(...))``."""
    if modality not in MODALITIES:
        raise ValueError(f"unknown modality {modality!r}")

    def deco(fn):
        key = (modality, name)
        if key in _REGISTRY:
            raise ValueError(f"op {key} registered twice")
        _REGISTRY[key] = OpInfo(name, modality, fn, dict(params), description)
        return fn

    return deco


def _ensure_loaded():
    # Import op modules lazily so `register` calls run exactly once.
    from . import image_ops, text_ops, ts_ops  # noqa: F401


def get_op(modality: str, name: str) -> Optional[OpInfo]:
    _ensure_loaded()
    return _REGISTRY.get((modality, name))


def list_ops(modality: str) -> List[OpInfo]:
    _ensure_loaded()
    return [info for (m, _), info in sorted(_REGISTRY.items()) if m == modality]


def describe_ops(modality: str) -> str:
    """Human/LLM-readable catalogue of the available ops and their params."""
    lines = []
    for info in list_ops(modality):
        lines.append(f"- {info.name}: {info.description}")
        for pname, p in info.params.items():
            lines.append(f"    * {pname}: {p.describe()}")
    return "\n".join(lines)
