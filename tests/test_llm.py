"""Phase 3 tests with a fake LLM: no API key, no network."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from augment import list_ops  # noqa: E402
from data import make_splits  # noqa: E402
from llm import LLMClient, build_messages, dataset_card, extract_json, llm_spec, random_spec  # noqa: E402

GOOD = {"name": "warp", "modality": "timeseries", "mode": "offline", "n_aug_per_sample": 3,
        "compose": "sequential",
        "ops": [{"name": "jitter", "p": 1.0, "params": {"sigma": 0.05}}], "notes": "test"}
BAD = {**GOOD, "ops": [{"name": "blur", "p": 1.0, "params": {}}]}


class FakeClient(LLMClient):
    """Returns canned answers in order; never calls an API."""

    def __init__(self, answers, tmp_path):
        super().__init__(model="fake", cache_dir=tmp_path)
        self.answers = list(answers)
        self.calls = 0

    def _call(self, messages):
        self.calls += 1
        return self.answers.pop(0)


def _ts_splits():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 60)
    X = np.stack([np.sin(np.linspace(0, 6, 50) * (1 + c)) + 0.1 * rng.normal(size=50) for c in y])
    return make_splits("toy", "timeseries", X.astype(np.float32), y, X[:20].astype(np.float32),
                       y[:20], ["a", "b"])


def test_extract_json_from_fenced_block_and_plain_text():
    assert extract_json("Sure:\n```json\n" + json.dumps(GOOD) + "\n```")["name"] == "warp"
    assert extract_json("here " + json.dumps(GOOD) + " done")["name"] == "warp"
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_repair_loop_sends_errors_back(tmp_path):
    client = FakeClient([json.dumps(BAD), "```json\n" + json.dumps(GOOD) + "\n```"], tmp_path)
    spec, log = llm_spec(client, [{"role": "user", "content": "x"}])
    assert spec is not None and log["attempts"] == 2
    assert "unknown timeseries op 'blur'" in log["conversation"][2]["content"]


def test_gives_up_after_max_repairs(tmp_path):
    client = FakeClient([json.dumps(BAD)] * 4, tmp_path)
    spec, log = llm_spec(client, [{"role": "user", "content": "x"}], max_repairs=3)
    assert spec is None and log["attempts"] == 4


def test_constraints_override_the_llm(tmp_path):
    client = FakeClient([json.dumps({**GOOD, "n_aug_per_sample": 20})], tmp_path)
    spec, _ = llm_spec(client, [{"role": "user", "content": "x"}], constraints={"n_aug_per_sample": 3})
    assert spec.n_aug_per_sample == 3


def test_answers_are_cached(tmp_path):
    msgs = [{"role": "user", "content": "x"}]
    client = FakeClient([json.dumps(GOOD)], tmp_path)
    first = client.chat(msgs, sample=0)
    assert client.chat(msgs, sample=0) == first and client.calls == 1
    offline = LLMClient(model="fake", cache_dir=tmp_path, offline=True)
    assert offline.chat(msgs, sample=0) == first
    with pytest.raises(RuntimeError):
        offline.chat(msgs, sample=1)


@pytest.mark.parametrize("modality", ["text", "image", "timeseries"])
def test_random_specs_are_valid(modality):
    for seed in range(20):
        spec = random_spec(modality, seed)
        assert 1 <= len(spec.ops) <= 3
        assert all(op.name in {o.name for o in list_ops(modality)} for op in spec.ops)


def test_card_and_prompt_use_training_data_only():
    ds = _ts_splits()
    card = dataset_card(ds, {"model": "resnet1d", "epochs": 5})
    assert "series length: 50" in card and "Classifier: resnet1d" in card
    blind = dataset_card(ds, {"model": "resnet1d", "epochs": 5}, detail="blind")
    assert "class-mean curves" not in blind and "toy" not in blind
    msgs = build_messages(card, "timeseries", {"n_aug_per_sample": 3})
    assert "window_warp" in msgs[1]["content"] and "must be 3" in msgs[1]["content"]


def test_run_llm_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import run_llm
    ds = _ts_splits()
    fake = FakeClient([json.dumps(GOOD), json.dumps(BAD), json.dumps(GOOD)], tmp_path / "cache")
    monkeypatch.setattr(run_llm, "get_data", lambda *a, **k: ds)
    monkeypatch.setattr(run_llm, "LLMClient", lambda **k: fake)
    monkeypatch.setattr(run_llm, "ROOT", tmp_path)
    monkeypatch.setattr(run_llm, "PHASE3", tmp_path / "phase3")
    monkeypatch.setattr(sys, "argv", ["run_llm.py", "--dataset", "toy", "--k", "2", "--seeds", "0",
                                      "--epochs", "2", "--results-dir", str(tmp_path / "res")])
    run_llm.main()
    summary = json.loads((tmp_path / "phase3" / "toy_llm_full.json").read_text())
    assert [c["attempts"] for c in summary["candidates"]] == [1, 2]
    assert summary["constraints"] == {"mode": "offline", "n_aug_per_sample": 3}
    assert 0.0 <= summary["selected_test_mean"] <= 1.0
