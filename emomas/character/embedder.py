"""
Embeddings for the per-character RAG.

Primary: an OpenAI-compatible /v1/embeddings server (llama-server --embedding
with Qwen3-Embedding-0.6B) at EMBED_ENDPOINT. Queries get Qwen3's instruction
prefix ("Instruct: <task>\\nQuery:<text>"); documents are embedded as plain
text, as the Qwen3-Embedding model card recommends. Under LLM_SERVER=llamacpp
each call sends cache_prompt=false and the embedding server's slots are erased
and verified afterwards (character/llm.py).

Fallback: when the server is unreachable, dataset.embedding.HashingEmbedder
(bag of hashed tokens), with a loud warning. The index manifest records which
embedder built it, so an index is never queried with a different embedder.
"""

import os
import sys
import urllib.error
from typing import List, Optional, Sequence

import numpy as np

from .llm import LlamaCppCache, _http, server_kind

QUERY_TASK = ("Given the current moment in a negotiation, retrieve this negotiator's "
              "own notes that help it respond in character")


def _unit(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class ServerEmbedder:
    def __init__(self, endpoint: str, model: str = "qwen3-embedding-0.6b",
                 kind: Optional[str] = None, timeout: float = 120.0):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.cache = LlamaCppCache(self.endpoint) if (kind or server_kind()) == "llamacpp" else None
        self.dim = None
        self.id = None

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        body = {"model": self.model, "input": list(texts)}
        if self.cache:
            body["cache_prompt"] = False
        try:
            r = _http("POST", f"{self.endpoint}/embeddings", body, timeout=self.timeout)
        finally:
            if self.cache:
                self.cache.clear_all()
        rows = sorted(r["data"], key=lambda d: d["index"])
        m = _unit(np.asarray([d["embedding"] for d in rows], dtype=np.float32))
        self.dim = m.shape[1]
        self.id = f"server:{self.model}:{self.dim}"
        return m

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([f"Instruct: {QUERY_TASK}\nQuery:{text}"])[0]


class FallbackEmbedder:
    def __init__(self, dim: int = 256):
        from dataset.embedding import HashingEmbedder
        self._h = HashingEmbedder(dim)
        self.dim = dim
        self.id = f"hashing:{dim}"

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return _unit(np.asarray([self._h(t) for t in texts], dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def make_embedder(endpoint: Optional[str] = None, model: Optional[str] = None,
                  allow_fallback: bool = True):
    """Server embedder if reachable, else the hashing fallback (loudly)."""
    endpoint = endpoint if endpoint is not None else os.environ.get("EMBED_ENDPOINT", "")
    model = model or os.environ.get("EMBED_MODEL", "qwen3-embedding-0.6b")
    if endpoint:
        emb = ServerEmbedder(endpoint, model)
        try:
            emb.embed_documents(["probe"])
            return emb
        except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
            reason = str(e)
        if not allow_fallback:
            raise RuntimeError(f"embedding server {endpoint} unreachable: {reason}")
    else:
        reason = "EMBED_ENDPOINT not set"
    print("!" * 78 + f"\n!!! EMBEDDINGS: FALLING BACK TO HashingEmbedder ({reason}).\n"
          "!!! Retrieval quality is keyword-level only. Start the embedding server.\n"
          + "!" * 78, file=sys.stderr, flush=True)
    return FallbackEmbedder()
