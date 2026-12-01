"""Text augmentations: the four EDA operations plus character-level noise.

EDA follows the reference implementation (github.com/jasonwei20/eda_nlp):
lower-case, strip punctuation, never touch stop words for synonym
replacement, WordNet synonyms. ``alpha`` is roughly the share of words
changed.

WordNet is needed for synonym_replace / random_insert:
    python -c "import nltk; nltk.download('wordnet')"
Without it those two ops quietly become no-ops (a warning is printed once),
so the pipeline still runs.
"""
from __future__ import annotations

import re
import warnings

import numpy as np

from .registry import Param, register

STOP_WORDS = set("""i me my myself we our ours ourselves you your yours yourself yourselves
he him his himself she her hers herself it its itself they them their theirs themselves what
which who whom this that these those am is are was were be been being have has had having do
does did doing a an the and but if or because as until while of at by for with about against
between into through during before after above below to from up down in out on off over under
again further then once here there when where why how all any both each few more most other some
such no nor not only own same so than too very s t can will just don should now""".split())

_wordnet = None
_warned = False


def _synonyms(word: str):
    global _wordnet, _warned
    if _wordnet is None:
        try:
            from nltk.corpus import wordnet as wn
            wn.synsets("test")  # raises LookupError if the corpus is missing
            _wordnet = wn
        except Exception:  # noqa: BLE001 - nltk missing or corpus not downloaded
            _wordnet = False
    if _wordnet is False:
        if not _warned:
            warnings.warn("WordNet not available: synonym ops are no-ops. "
                          "Run: python -c \"import nltk; nltk.download('wordnet')\"")
            _warned = True
        return []
    out = set()
    for syn in _wordnet.synsets(word):
        for lemma in syn.lemmas():
            s = re.sub(r"[^a-z ]", "", lemma.name().replace("_", " ").replace("-", " ").lower()).strip()
            if s and s != word:
                out.add(s)
    return sorted(out)


def _clean(text: str):
    text = re.sub(r"[^a-z ]", " ", text.lower().replace("'", "").replace("-", " "))
    return [w for w in text.split() if w]


def _n_changes(words, alpha):
    return max(1, int(round(alpha * len(words))))


@register("text", "synonym_replace", "replace random non-stop words with a WordNet synonym",
          alpha=Param("float", 0.1, 0.0, 0.5, "share of words changed"))
def synonym_replace(text, rng, alpha):
    words = _clean(text)
    if not words:
        return text
    candidates = [w for w in dict.fromkeys(words) if w not in STOP_WORDS]
    rng.shuffle(candidates)
    n, done = _n_changes(words, alpha), 0
    for cand in candidates:
        syns = _synonyms(cand)
        if syns:
            choice = syns[rng.integers(len(syns))]
            words = [choice if w == cand else w for w in words]
            done += 1
        if done >= n:
            break
    return " ".join(words)


@register("text", "random_insert", "insert synonyms of random words at random positions",
          alpha=Param("float", 0.1, 0.0, 0.5))
def random_insert(text, rng, alpha):
    words = _clean(text)
    if not words:
        return text
    for _ in range(_n_changes(words, alpha)):
        for _attempt in range(10):
            syns = _synonyms(words[rng.integers(len(words))])
            if syns:
                words.insert(int(rng.integers(len(words) + 1)), syns[rng.integers(len(syns))])
                break
    return " ".join(words)


@register("text", "random_swap", "swap the positions of two random words, n times",
          alpha=Param("float", 0.1, 0.0, 0.5))
def random_swap(text, rng, alpha):
    words = _clean(text)
    if len(words) < 2:
        return " ".join(words) or text
    for _ in range(_n_changes(words, alpha)):
        i, j = rng.choice(len(words), size=2, replace=False)
        words[i], words[j] = words[j], words[i]
    return " ".join(words)


@register("text", "random_delete", "delete each word with probability alpha (keeps at least one)",
          alpha=Param("float", 0.1, 0.0, 0.5))
def random_delete(text, rng, alpha):
    words = _clean(text)
    if len(words) <= 1:
        return " ".join(words) or text
    kept = [w for w in words if rng.random() > alpha]
    return " ".join(kept) if kept else words[rng.integers(len(words))]


@register("text", "char_noise", "typo-style noise: swap, drop or duplicate characters inside words",
          rate=Param("float", 0.05, 0.0, 0.3, "probability per word"))
def char_noise(text, rng, rate):
    out = []
    for w in text.split():
        if len(w) > 3 and rng.random() < rate:
            i = int(rng.integers(1, len(w) - 1))
            kind = rng.integers(3)
            if kind == 0:
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif kind == 1:
                w = w[:i] + w[i + 1:]
            else:
                w = w[:i] + w[i] + w[i:]
        out.append(w)
    return " ".join(out) if out else text
