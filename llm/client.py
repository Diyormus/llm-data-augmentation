"""OpenAI-compatible chat client (GWDG SAIA) with an on-disk answer cache.

Needs GWDG_API_KEY; optional GWDG_MODEL. `python -m llm.client` lists models.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
GWDG_BASE_URL = "https://chat-ai.academiccloud.de/v1"
# example model from the GWDG docs; override with GWDG_MODEL
DEFAULT_MODEL = "meta-llama-3.1-8b-instruct"
DEFAULT_CACHE = ROOT / "results" / "llm_cache"

Messages = List[Dict[str, str]]


class LLMClient:
    """``chat(messages, sample)`` returns the answer text, served from the cache if possible.

    ``sample`` distinguishes repeated calls with the same prompt: at temperature > 0,
    sample=0,1,2,... gives K different candidates that are each cached separately.
    """

    def __init__(self, model: Optional[str] = None, temperature: float = 0.7,
                 base_url: Optional[str] = None, api_key: Optional[str] = None,
                 cache_dir: Path = DEFAULT_CACHE, offline: bool = False, max_retries: int = 3):
        self.model = model or os.environ.get("GWDG_MODEL", DEFAULT_MODEL)
        self.temperature = temperature
        self.base_url = base_url or os.environ.get("GWDG_API_URL", GWDG_BASE_URL)
        self.api_key = api_key or os.environ.get("GWDG_API_KEY")
        self.cache_dir = Path(cache_dir)
        self.offline = offline
        self.max_retries = max_retries
        self._client = None

    def cache_key(self, messages: Messages, sample: int) -> str:
        blob = json.dumps({"model": self.model, "temperature": self.temperature,
                           "messages": messages, "sample": sample}, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:16]

    def chat(self, messages: Messages, sample: int = 0) -> str:
        path = self.cache_dir / f"{self.cache_key(messages, sample)}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["answer"]
        if self.offline:
            raise RuntimeError(f"offline mode and no cached answer ({path.name})")
        answer = self._call(messages)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "model": self.model, "temperature": self.temperature, "sample": sample,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "messages": messages, "answer": answer,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        return answer

    def _call(self, messages: Messages) -> str:
        client = self._get_client()
        for attempt in range(self.max_retries):
            try:
                resp = client.chat.completions.create(
                    model=self.model, messages=messages, temperature=self.temperature)
                return resp.choices[0].message.content or ""
            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise
                wait = 5 * 2 ** attempt
                print(f"  LLM call failed ({type(e).__name__}: {e}); retrying in {wait}s")
                time.sleep(wait)
        raise RuntimeError("unreachable")

    def _get_client(self):
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("set the GWDG_API_KEY environment variable (see llm/client.py)")
            from openai import OpenAI  # imported lazily: tests and cached runs don't need it
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def list_models(self) -> List[str]:
        return sorted(m.id for m in self._get_client().models.list().data)


if __name__ == "__main__":
    for name in LLMClient().list_models():
        print(name)
