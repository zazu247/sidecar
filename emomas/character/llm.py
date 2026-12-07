"""
Stateless model calls for characters, with server-cache clearing.

Every call a character makes is ONE request with no conversation memory:
  chat:       [system (character + retrieved notes), user (role template + transcript)]
  embeddings: the texts to embed
and, when LLM_SERVER=llamacpp (Addi's hard requirement: "the qwen cache remains
cleared after each character use"):
  1. the request carries cache_prompt=false, so nothing cached is reused;
  2. the chat reply must report timings.cache_n == 0 (proof of no reuse);
  3. after the call every slot is erased (POST /slots/<id>?action=erase), and a
     second erase must report n_erased == 0 (proof the slot is empty).
Any failure raises CacheClearError; it is never skipped silently. The vLLM path
(LLM_SERVER unset or "vllm") sends none of this: vLLM keeps no prompt state we
can clear this way and may reject unknown fields.

llama-server must run with --slot-save-path (this build refuses slot actions
without it) and, for the strongest guarantee, --no-cache-prompt --cache-ram 0.

Standard library only (urllib); no OpenAI client state is involved.
"""

import json
import os
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple


class CacheClearError(RuntimeError):
    """The server cache could not be cleared or verified. Never ignore this."""


def server_kind() -> str:
    return os.environ.get("LLM_SERVER", "vllm").strip().lower()


def _root(endpoint: str) -> str:
    e = endpoint.rstrip("/")
    return e[:-3] if e.endswith("/v1") else e


def _http(method: str, url: str, body: Optional[dict] = None, timeout: float = 120.0):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw.decode("utf-8")) if raw else {}


class LlamaCppCache:
    """Erase and verify every slot of one llama-server."""

    def __init__(self, endpoint: str, timeout: float = 30.0):
        self.root = _root(endpoint)
        self.timeout = timeout
        self.erase_count = 0

    def slot_ids(self) -> List[int]:
        try:
            slots = _http("GET", f"{self.root}/slots", timeout=self.timeout)
        except Exception as e:
            raise CacheClearError(f"cannot list slots at {self.root}/slots "
                                  f"(server started with --no-slots?): {e}") from e
        return [int(s["id"]) for s in slots]

    def _erase(self, sid: int) -> int:
        try:
            r = _http("POST", f"{self.root}/slots/{sid}?action=erase", {}, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:200]
            raise CacheClearError(f"slot {sid} erase refused ({e.code}): {detail}. "
                                  f"Start llama-server with --slot-save-path.") from e
        except Exception as e:
            raise CacheClearError(f"slot {sid} erase failed: {e}") from e
        if "n_erased" not in r:
            raise CacheClearError(f"slot {sid} erase gave no n_erased: {r}")
        return int(r["n_erased"])

    def clear_all(self) -> Dict[int, int]:
        """Erase every slot, then erase again and require 0 tokens left."""
        erased = {}
        for sid in self.slot_ids():
            erased[sid] = self._erase(sid)
            left = self._erase(sid)
            if left != 0:
                raise CacheClearError(f"slot {sid} still held {left} tokens after erase")
        self.erase_count += 1
        return erased


class StatelessChat:
    """One system + one user message per call; nothing kept between calls."""

    def __init__(self, endpoint: Optional[str] = None, model: Optional[str] = None,
                 kind: Optional[str] = None, timeout: float = 300.0, erase_slots: bool = True):
        """erase_slots=False is only for calls made on NO character's behalf (offline
        calibration); character calls always erase."""
        self.endpoint = (endpoint or os.environ.get("VLLM_ENDPOINT",
                                                    "http://coherence_vllm:8000/v1")).rstrip("/")
        self.model = model or os.environ.get("VLLM_MODEL", "Qwen/Qwen2-7B-Instruct")
        self.kind = (kind or server_kind())
        self.timeout = timeout
        self.no_prompt_cache = self.kind == "llamacpp"
        self.cache = LlamaCppCache(self.endpoint) if (self.no_prompt_cache and erase_slots) else None
        self.calls = 0

    def complete(self, system: str, user: str, temperature: float = 0.7,
                 max_tokens: int = 256, extra: Optional[Dict] = None) -> Tuple[str, Dict]:
        """extra: further request fields (e.g. logprobs); the reply's logprobs,
        when present, are returned in info["logprobs"]."""
        body = {"model": self.model, "temperature": float(temperature),
                "max_tokens": int(max_tokens), "stream": False,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        if extra:
            body.update({k: v for k, v in extra.items() if k not in ("messages", "cache_prompt")})
        if self.no_prompt_cache:
            body["cache_prompt"] = False
        info: Dict = {}
        try:
            resp = _http("POST", f"{self.endpoint}/chat/completions", body, timeout=self.timeout)
            choice = (resp.get("choices") or [{}])[0]
            text = choice.get("message", {}).get("content") or ""
            info["finish_reason"] = choice.get("finish_reason")   # "length" = cut off at max_tokens
            if choice.get("logprobs"):
                info["logprobs"] = choice["logprobs"]
            if self.no_prompt_cache:
                cache_n = (resp.get("timings") or {}).get("cache_n")
                info["cache_n"] = cache_n
                if cache_n not in (0, None):
                    raise CacheClearError(f"server reused {cache_n} cached prompt tokens")
        finally:
            if self.cache:                      # clear even if the call failed
                info["erased"] = self.cache.clear_all()
        self.calls += 1
        return text.strip(), info
