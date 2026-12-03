"""Phase 3: let an LLM write augmentation specs (see run_llm.py)."""
from .cards import dataset_card
from .client import LLMClient
from .prompt import build_messages, extract_json
from .propose import llm_spec, random_spec

__all__ = ["LLMClient", "dataset_card", "build_messages", "extract_json", "llm_spec", "random_spec"]
