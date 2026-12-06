"""
Qwen3-Embedding ring encoder (CLAUDE.md §4/§5: "505 Qwen3-Embedding dims + 7
Ekman floats = 512").

  semantic slice (dim - 7 = 505): the server's embedding, Matryoshka-truncated
      to the first 505 dims and re-normalised. Qwen3-Embedding is trained with
      MRL, so a prefix is itself a usable embedding (0.6B returns 1024 dims).
      If a model returns FEWER dims than the slice, it is zero-padded on the
      right: deterministic, and it leaves every cosine between two padded
      vectors exactly as the model gave it. (A random projection would not.)
  affect slice (7): from an AffectEncoder (the lexicon stand-in for j-hartmann).
      With affect_dim=0 the whole 512 vector is Qwen3 (first 512 dims).

HTTP goes through character.embedder.ServerEmbedder, i.e. the repo's existing
OpenAI-compatible POST <base>/v1/embeddings path, including the llama.cpp cache
rule (LLM_SERVER=llamacpp: cache_prompt=false, every slot erased and verified
after every call; a failure there raises CacheClearError and is never
swallowed).

Base URL: argument, else QWEN3_EMBED_URL, else EMBED_ENDPOINT, else
http://127.0.0.1:8081/v1 ("/v1" is appended if missing). Timeout: 10 s.

Failure: an unreachable / timed-out / malformed server raises
EncoderUnavailable. Only if a `fallback` encoder is given (the repo's embedder
does the same, loudly) is its vector returned instead, with a stderr warning;
encode_tagged() then reports the fallback's id, so a store never mixes the two
spaces.
"""

import os
import socket
import sys
import urllib.error
from typing import Optional, Sequence, Tuple

import numpy as np

from .affect import AffectEncoder
from .base import AFFECT_DIM, RING_DIM, EncoderUnavailable, RingEncoder, assemble, unit

DEFAULT_BASE_URL = "http://127.0.0.1:8081/v1"
DEFAULT_MODEL = "qwen3-embedding-0.6b"
DEFAULT_TIMEOUT_S = 10.0

_UNREACHABLE = (urllib.error.URLError, OSError, socket.timeout, KeyError, ValueError, TypeError)


def _v1(url: str) -> str:
    url = url.rstrip("/")
    return url if url.endswith("/v1") else url + "/v1"


def fit_dim(v: np.ndarray, n: int) -> np.ndarray:
    """First n dims (Matryoshka) or zero-pad to n, then L2-normalise."""
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    if v.shape[0] >= n:
        out = v[:n]
    else:
        out = np.concatenate([v, np.zeros(n - v.shape[0], dtype=np.float32)])
    return unit(out)


class Qwen3Encoder(RingEncoder):
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 dim: int = RING_DIM, affect_dim: int = AFFECT_DIM,
                 timeout: float = DEFAULT_TIMEOUT_S,
                 affect: Optional[AffectEncoder] = None,
                 fallback: Optional[RingEncoder] = None,
                 kind: Optional[str] = None,
                 sem_weight: float = 1.0, affect_weight: float = 1.0):
        from character.embedder import ServerEmbedder   # emomas/ must be on sys.path

        if dim <= affect_dim:
            raise ValueError(f"dim {dim} must exceed affect_dim {affect_dim}")
        self.base_url = _v1(base_url or os.environ.get("QWEN3_EMBED_URL")
                            or os.environ.get("EMBED_ENDPOINT") or DEFAULT_BASE_URL)
        self.model = model or os.environ.get("EMBED_MODEL", DEFAULT_MODEL)
        self.dim, self.affect_dim = dim, affect_dim
        self.sem_weight, self.affect_weight = sem_weight, affect_weight
        self.affect = affect or AffectEncoder(dim=dim, affect_dim=affect_dim)
        if fallback is not None and (fallback.dim, fallback.affect_dim) != (dim, affect_dim):
            raise ValueError("fallback encoder must have the same dim / affect_dim")
        self.fallback = fallback
        self._server = ServerEmbedder(self.base_url, self.model, kind=kind, timeout=timeout)
        self.id = f"qwen3:{self.model}:{self.sem_dim}:{affect_dim}"
        self.native_dim: Optional[int] = None          # what the server last returned
        self.fallbacks = 0

    # ---- server ----
    def _semantic(self, texts: Sequence[str]) -> np.ndarray:
        from character.llm import CacheClearError
        try:
            m = self._server.embed_documents(list(texts))
        except CacheClearError as e:
            # The slot erase in ServerEmbedder's `finally` failed. If that is only
            # because the server is down (the request itself never got through),
            # report it as unavailable; any other cache failure stays loud.
            if isinstance(e.__context__, _UNREACHABLE) or isinstance(e.__cause__, _UNREACHABLE):
                raise EncoderUnavailable(f"embedding server {self.base_url} unreachable: "
                                         f"{e.__context__ or e.__cause__}") from e
            raise
        except _UNREACHABLE as e:
            raise EncoderUnavailable(f"embedding server {self.base_url} failed: "
                                     f"{type(e).__name__}: {e}") from e
        if m.ndim != 2 or m.shape[0] != len(texts) or m.shape[1] == 0 or not np.isfinite(m).all():
            raise EncoderUnavailable(f"embedding server {self.base_url} returned shape {m.shape}")
        self.native_dim = int(m.shape[1])
        return np.stack([fit_dim(row, self.sem_dim) for row in m])

    def _warn_fallback(self, err: Exception) -> None:
        self.fallbacks += 1
        print("!" * 78 + f"\n!!! RING ENCODER: Qwen3 unavailable ({err}).\n"
              f"!!! Falling back to {self.fallback.id}; vectors are tagged with that id.\n"
              + "!" * 78, file=sys.stderr, flush=True)

    # ---- RingEncoder ----
    def slices(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        """Raises EncoderUnavailable (no fallback here: slices of two different
        encoders must not be mixed inside one ring vector)."""
        sem = self._semantic([text])[0]
        aff = self.affect.ekman(text) if self.affect_dim else np.zeros(0, dtype=np.float32)
        return sem, aff

    def encode_tagged(self, text: str) -> Tuple[np.ndarray, str]:
        try:
            sem, aff = self.slices(text)
        except EncoderUnavailable as e:
            if self.fallback is None:
                raise
            self._warn_fallback(e)
            return self.fallback.encode_tagged(text)
        return assemble(sem, aff, self.sem_weight, self.affect_weight), self.id

    def encode_many(self, texts: Sequence[str]) -> np.ndarray:
        """One HTTP call for the batch. With a fallback, the whole batch falls back."""
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        try:
            sems = self._semantic(texts)
        except EncoderUnavailable as e:
            if self.fallback is None:
                raise
            self._warn_fallback(e)
            return self.fallback.encode_many(texts)
        rows = []
        for t, sem in zip(texts, sems):
            aff = self.affect.ekman(t) if self.affect_dim else np.zeros(0, dtype=np.float32)
            rows.append(assemble(sem, aff, self.sem_weight, self.affect_weight))
        return np.stack(rows)
