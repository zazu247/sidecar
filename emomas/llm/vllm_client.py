"""
Local vLLM client shim for the EmoMAS sidecar (defensive build).

Talks to the shared, stateless `coherence_vllm` container over its
OpenAI-compatible API (no OpenAI/DeepSeek dependency, no network egress
beyond the internal inference bus). Mirrors the LangChain-compatible
`invoke(...) -> obj.content` contract used elsewhere in emomas/llm, and
adds `coherence_matrix(...)` which returns the grammar-constrained 7x4
emotional-coherence matrix.

Env:
  VLLM_ENDPOINT   e.g. http://coherence_vllm:8000/v1   (OpenAI base_url)
  VLLM_MODEL      e.g. Qwen/Qwen2-7B-Instruct
  VLLM_API_KEY    optional; vLLM ignores it, defaults to "EMPTY"
"""

import os
import json
from typing import Any, Dict, List, Optional

# 7 Ekman-style classes used across emomas (coherence_agents.py order).
EMOTIONS: List[str] = ["happy", "surprising", "angry", "sad", "disgust", "fear", "neutral"]
# 4 negotiation phases (coherence_agents._determine_phase).
PHASES: List[str] = ["opening", "development", "intensive", "closing"]

# Hard temperature envelope (CLAUDE.md §4): clamp modulated temps to [0.1, 1.1].
TEMP_MIN, TEMP_MAX = 0.1, 1.1
# Phase 4 ("intensive"/crisis) precision lock-in multiplier.
CRISIS_PHASE = "intensive"
CRISIS_TEMP_MULT = 0.7


def clamp_temperature(t: float) -> float:
    """Clamp any modulated temperature into the allowed envelope."""
    try:
        t = float(t)
    except (TypeError, ValueError):
        t = 0.7
    return max(TEMP_MIN, min(TEMP_MAX, t))


def phase_modulated_temperature(base_temp: float, phase: Optional[str]) -> float:
    """Apply the crisis-phase multiplier, then clamp."""
    t = float(base_temp)
    if phase == CRISIS_PHASE:
        t *= CRISIS_TEMP_MULT
    return clamp_temperature(t)


# JSON schema for the 7x4 matrix: 4 phases, each a distribution over 7 emotions,
# plus a concrete selection and a (pre-clamp) temperature suggestion.
def _coherence_schema() -> Dict[str, Any]:
    emotion_props = {e: {"type": "number", "minimum": 0.0, "maximum": 1.0} for e in EMOTIONS}
    phase_obj = {
        "type": "object",
        "properties": dict(emotion_props),
        "required": list(EMOTIONS),
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "phase_scores": {
                "type": "object",
                "properties": {p: dict(phase_obj) for p in PHASES},
                "required": list(PHASES),
                "additionalProperties": False,
            },
            "selected_phase": {"type": "string", "enum": list(PHASES)},
            "selected_emotion": {"type": "string", "enum": list(EMOTIONS)},
            "temperature": {"type": "number", "minimum": TEMP_MIN, "maximum": TEMP_MAX},
            "reasoning": {"type": "string"},
        },
        "required": ["phase_scores", "selected_phase", "selected_emotion", "temperature"],
        "additionalProperties": False,
    }


COHERENCE_SCHEMA: Dict[str, Any] = _coherence_schema()


class _AIMessage:
    """Minimal LangChain-compatible message (same shape emomas expects)."""
    def __init__(self, content: str):
        self.content = content
        self.type = "ai"


def _to_openai_messages(messages: Any) -> List[Dict[str, str]]:
    """Accept LangChain messages, dicts, or a raw string."""
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    out: List[Dict[str, str]] = []
    for msg in messages:
        if isinstance(msg, dict):
            out.append({"role": msg.get("role", "user"), "content": str(msg.get("content", ""))})
            continue
        content = getattr(msg, "content", None)
        content = content if content is not None else str(msg)
        mtype = getattr(msg, "type", None)
        role = {"human": "user", "ai": "assistant", "system": "system"}.get(mtype, "user")
        out.append({"role": role, "content": content})
    return out


class VLLMCoherenceClient:
    """OpenAI-compatible client for the local coherence_vllm container."""

    def __init__(self, endpoint: Optional[str] = None, model: Optional[str] = None,
                 role: str = "coherence"):
        self.endpoint = endpoint or os.environ.get("VLLM_ENDPOINT", "http://coherence_vllm:8000/v1")
        self.model = model or os.environ.get("VLLM_MODEL", "Qwen/Qwen2-7B-Instruct")
        self.role = role
        # Imported lazily so this module byte-compiles without openai installed.
        from openai import OpenAI
        self.client = OpenAI(base_url=self.endpoint,
                             api_key=os.environ.get("VLLM_API_KEY", "EMPTY"))

    # ---- generic chat (LangChain-compatible) ----
    def invoke(self, messages: Any, temperature: float = 0.7,
               max_tokens: int = 512, **kwargs) -> _AIMessage:
        api_messages = _to_openai_messages(messages)
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=api_messages,
                temperature=clamp_temperature(temperature),
                max_tokens=max_tokens,
                stream=False,
            )
            return _AIMessage(resp.choices[0].message.content or "")
        except Exception as e:  # keep the pod alive; surface the error as content
            return _AIMessage(f"Error: vLLM call failed - {e}")

    # ---- grammar-constrained 7x4 emotional-coherence matrix ----
    def coherence_matrix(self, messages: Any, temperature: float = 0.7,
                         max_tokens: int = 768) -> Dict[str, Any]:
        """
        Return the 7x4 matrix as a dict validated against COHERENCE_SCHEMA.
        Uses OpenAI-style structured output (response_format json_schema),
        which vLLM and llama-server both enforce. The returned 'temperature'
        is re-clamped here and crisis-phase-adjusted so callers never receive
        a value outside [0.1, 1.1].
        """
        api_messages = _to_openai_messages(messages)
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=api_messages,
                temperature=clamp_temperature(temperature),
                max_tokens=max_tokens,
                stream=False,
                response_format={"type": "json_schema",
                                 "json_schema": {"name": "coherence_matrix",
                                                 "schema": COHERENCE_SCHEMA,
                                                 "strict": True}},
            )
            data = json.loads(resp.choices[0].message.content)
        except Exception as e:
            # Deterministic, schema-valid fallback so downstream math never breaks.
            data = self._fallback_matrix(reason=str(e))

        # Enforce the temperature envelope regardless of what the model emitted.
        sel_phase = data.get("selected_phase")
        data["temperature"] = phase_modulated_temperature(
            data.get("temperature", temperature), sel_phase)
        return data

    @staticmethod
    def _fallback_matrix(reason: str = "") -> Dict[str, Any]:
        uniform = {e: round(1.0 / len(EMOTIONS), 4) for e in EMOTIONS}
        return {
            "phase_scores": {p: dict(uniform) for p in PHASES},
            "selected_phase": "opening",
            "selected_emotion": "neutral",
            "temperature": 0.7,
            "reasoning": f"fallback (uniform): {reason}" if reason else "fallback (uniform)",
        }

    def cleanup(self):  # parity with LLMWrapper
        pass
