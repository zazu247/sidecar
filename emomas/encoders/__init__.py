"""Ring encoders: text -> the 512-value split-slice ring vector (CLAUDE.md §4/§5).

    AffectEncoder  deterministic lexicon affect + hashed lexical semantic slice
    Qwen3Encoder   Qwen3-Embedding (llama-server /v1/embeddings) semantic slice
                   + the affect slice; imported lazily (it needs character/)
"""
from .affect import AffectEncoder, ekman
from .base import (AFFECT_DIM, EKMAN_LABELS, RING_DIM, EncoderError, EncoderUnavailable,
                   RingEncoder, assemble, ring_providers, unit)

__all__ = [
    "AFFECT_DIM", "EKMAN_LABELS", "RING_DIM", "EncoderError", "EncoderUnavailable",
    "RingEncoder", "AffectEncoder", "ekman", "assemble", "ring_providers", "unit",
]
