"""Tests for the spec format, the op registry and the engine (offline, fast)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from augment import Augmenter, SpecError, empty_spec, list_ops, parse_spec  # noqa: E402
from augment import text_ops  # noqa: E402

RNG = np.random.default_rng(0)
SERIES = np.sin(np.linspace(0, 6, 120)).astype(np.float32)
IMAGE = (RNG.random((32, 32, 3)) * 255).astype(np.uint8)
SENTENCE = "What is the capital city of France ?"


@pytest.fixture(autouse=True)
def fake_wordnet(monkeypatch):
    """WordNet may not be downloaded; use a tiny synonym table instead."""
    table = {"capital": ["majuscule", "uppercase"], "city": ["metropolis", "town"],
             "france": ["gaul"]}
    monkeypatch.setattr(text_ops, "_synonyms", lambda w: table.get(w, []))


@pytest.mark.parametrize("path", sorted((ROOT / "specs" / "paper").glob("*.json")))
def test_paper_specs_are_valid(path):
    spec = parse_spec(path)
    assert spec.ops and len(spec.hash()) == 10


def test_errors_are_readable_and_complete():
    bad = {"modality": "timeseries", "ops": [
        {"name": "jiter"},
        {"name": "window_warp", "params": {"window_ratio": 0.9, "foo": 1}},
    ]}
    with pytest.raises(SpecError) as e:
        parse_spec(bad)
    msg = " ".join(e.value.errors)
    assert "unknown timeseries op 'jiter'" in msg
    assert "above the maximum" in msg and "unknown parameter" in msg


def test_schema_errors_and_bad_json():
    with pytest.raises(SpecError):
        parse_spec('{"modality": "audio"}')
    with pytest.raises(SpecError):
        parse_spec("{not json")
    with pytest.raises(SpecError):
        parse_spec({"modality": "text", "mode": "online", "ops": [{"name": "random_swap"}]})


def test_hash_ignores_name_but_not_params():
    a = {"name": "a", "modality": "timeseries", "ops": [{"name": "jitter", "params": {"sigma": 0.03}}]}
    b = dict(a, name="b", notes="x")
    c = {"name": "a", "modality": "timeseries", "ops": [{"name": "jitter", "params": {"sigma": 0.05}}]}
    assert parse_spec(a).hash() == parse_spec(b).hash() != parse_spec(c).hash()


@pytest.mark.parametrize("modality,sample", [("timeseries", SERIES), ("image", IMAGE), ("text", SENTENCE)])
def test_every_op_keeps_type_and_shape(modality, sample):
    for info in list_ops(modality):
        params, errs = info.resolve({})
        assert not errs, (info.name, errs)
        out = info.fn(sample.copy() if isinstance(sample, np.ndarray) else sample,
                      np.random.default_rng(1), **params)
        if modality == "text":
            assert isinstance(out, str) and out.strip(), info.name
        else:
            assert out.shape == sample.shape, info.name
            assert np.isfinite(np.asarray(out, dtype=float)).all(), info.name
        if modality == "image":
            assert out.dtype == np.uint8, info.name


def test_synonym_ops_change_text():
    out = text_ops.synonym_replace(SENTENCE.lower(), np.random.default_rng(0), alpha=0.3)
    assert out != "what is the capital city of france"


def test_offline_expand_sizes_and_originals_kept():
    aug = Augmenter(ROOT / "specs" / "paper" / "ucr_window_warp.json", seed=0)
    X = np.stack([SERIES] * 4)
    y = np.array([0, 1, 0, 1])
    X2, y2 = aug.expand(X, y)
    assert X2.shape == (16, 120) and len(y2) == 16
    assert np.array_equal(X2[:4], X) and np.array_equal(y2[:4], y)


def test_engine_is_deterministic_per_seed():
    spec = {"modality": "timeseries", "n_aug_per_sample": 2,
            "ops": [{"name": "jitter"}, {"name": "magnitude_warp", "p": 0.5}]}
    X = np.stack([SERIES] * 3)
    a1, _ = Augmenter(spec, seed=7).expand(X, np.zeros(3))
    a2, _ = Augmenter(spec, seed=7).expand(X, np.zeros(3))
    a3, _ = Augmenter(spec, seed=8).expand(X, np.zeros(3))
    assert np.allclose(a1, a2) and not np.allclose(a1, a3)


def test_one_of_uses_a_single_op():
    spec = {"modality": "timeseries", "compose": "one_of", "n_aug_per_sample": 1,
            "ops": [{"name": "flip_sign", "p": 1.0}, {"name": "scaling", "p": 0.0}]}
    out = Augmenter(spec, seed=0)(SERIES.copy())
    assert np.allclose(out, -SERIES)  # only flip_sign can ever be picked


def test_empty_spec_is_identity():
    X, y = np.stack([SERIES] * 2), np.array([0, 1])
    X2, y2 = Augmenter(empty_spec("timeseries")).expand(X, y)
    assert X2 is X and np.array_equal(y2, y)


def test_online_image_spec_does_not_expand():
    aug = Augmenter(ROOT / "specs" / "paper" / "cifar10_trivialaugment.json", seed=0)
    X = np.stack([IMAGE] * 3)
    X2, _ = aug.expand(X, np.zeros(3))
    assert X2 is X
    assert aug(IMAGE.copy()).shape == IMAGE.shape
