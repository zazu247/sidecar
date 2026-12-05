"""
Dedup embeddings.

Production swaps in the CPU semantic encoder (Qwen3-Embedding-0.6B). For tests
and offline runs with no model, HashingEmbedder gives a deterministic, dependency
-free bag-of-hashed-tokens vector — enough for the cosine-similarity dedup gate.
"""

import hashlib
import math
import re
from typing import Callable, List, Sequence

_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    def __init__(self, dim: int = 128):
        self.dim = dim

    def __call__(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for tok in _TOKEN.findall((text or "").lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        return _l2_normalize(vec)


def _l2_normalize(v: Sequence[float]) -> List[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else list(v)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """True cosine similarity. Normalises its inputs, so the 0.88 dedup
    threshold means the same thing whether or not the production encoder
    returns unit-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def is_duplicate(candidate: Sequence[float], existing: Sequence[Sequence[float]],
                 threshold: float = 0.88) -> bool:
    return any(cosine(candidate, e) > threshold for e in existing)


Embedder = Callable[[str], List[float]]
