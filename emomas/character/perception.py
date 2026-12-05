"""
What one character perceives and evaluates each turn, from its OWN state only.

read_counterpart: a stateless classifier call (cache cleared like every other
call) on the counterpart's last line. Returns one of the 7 EmoMAS emotions, a
confidence and the runner-up, from the first reply token's probabilities when
the server returns them (llama-server and vLLM do, via logprobs). The raw reply
is kept. A reply that names no emotion is "unparsed": it is logged as such and
never silently turned into neutral (the emotion model is then given "neutral"
as an explicit, logged fallback).

Diagnosis (2026-12-05): the old one-word read returned "neutral" on all 14
turns because the characters' lines are businesslike, not because parsing
failed: clearly angry / scared / happy probe lines were labelled correctly.
The probabilities now show the secondary emotion and how sure the read is.

evaluation_line: one short private line for that character's own prompt (never
relayed): how it reads the other side (emotion, confidence, pressure from its
manipulation posterior in plain words) and where it stands (own last position
vs theirs, and the gap against its own target).
"""

import math
import re
from typing import Dict, List, Optional

EMOTIONS7 = ("happy", "surprising", "angry", "sad", "disgust", "fear", "neutral")
SYNONYMS = {
    "happy": "happy", "joy": "happy", "joyful": "happy", "pleased": "happy", "optimistic": "happy",
    "surprising": "surprising", "surprise": "surprising", "surprised": "surprising",
    "angry": "angry", "anger": "angry", "frustrated": "angry", "annoyed": "angry",
    "sad": "sad", "sadness": "sad", "disappointed": "sad",
    "disgust": "disgust", "disgusted": "disgust",
    "fear": "fear", "afraid": "fear", "fearful": "fear", "scared": "fear", "anxious": "fear",
    "worried": "fear", "nervous": "fear",
    "neutral": "neutral", "calm": "neutral",
}
CLASSIFIER_SYSTEM = "You classify the emotion of one negotiation message. Reply with one word."
EMOTION_CODE = {"happy": "J", "surprising": "Su", "angry": "A", "sad": "S", "disgust": "D",
                "fear": "F", "neutral": "N"}


def parse_reply(text: str) -> Optional[str]:
    """First emotion word in the reply (synonyms mapped), else None."""
    for w in re.findall(r"[a-z]+", (text or "").lower()):
        if w in SYNONYMS:
            return SYNONYMS[w]
    return None


def _token_emotion(tok: str) -> Optional[str]:
    t = re.sub(r"[^a-z]", "", (tok or "").lower())
    if len(t) < 2:
        return None
    hits = {e for w, e in SYNONYMS.items() if w.startswith(t)}
    return hits.pop() if len(hits) == 1 else None


def distribution(logprobs: Optional[Dict]) -> Dict[str, float]:
    """Emotion probabilities from the first reply token's top alternatives
    (normalised over the tokens that name an emotion). {} if unavailable."""
    try:
        first = (logprobs or {}).get("content")[0]
        alts = first.get("top_logprobs") or [first]
    except (TypeError, IndexError, AttributeError):
        return {}
    mass: Dict[str, float] = {}
    for a in alts:
        e = _token_emotion(a.get("token", ""))
        if e:
            mass[e] = mass.get(e, 0.0) + math.exp(float(a.get("logprob", -50.0)))
    z = sum(mass.values())
    return {e: round(p / z, 4) for e, p in sorted(mass.items(), key=lambda kv: -kv[1])} if z > 0 else {}


def read_counterpart(chat, text: str, scenario_type: str = "debt") -> Dict:
    """-> {"label": emotion | "unparsed" | "none", "confidence", "second", "dist",
    "raw", "model_input"} ; model_input is what the emotion model receives."""
    if not text:
        return {"label": "none", "confidence": None, "second": None, "dist": {}, "raw": "",
                "model_input": "neutral"}
    from llm.prompt_templates import PromptTemplates
    prompt = PromptTemplates.get_emotion_detection_prompt(scenario_type).format(message=text)
    raw, info = chat.complete(CLASSIFIER_SYSTEM, prompt, temperature=0.1, max_tokens=4,
                              extra={"logprobs": True, "top_logprobs": 10})
    label = parse_reply(raw)
    dist = distribution(info.get("logprobs"))
    if label is None:
        return {"label": "unparsed", "confidence": None, "second": None, "dist": dist, "raw": raw,
                "model_input": "neutral"}
    ranked = [e for e in dist if e != label]
    return {"label": label, "confidence": dist.get(label), "dist": dist, "raw": raw,
            "second": (ranked[0], dist[ranked[0]]) if ranked else None, "model_input": label}


# ------------------------------------------------------------------ evaluation
def pressure_words(p: Optional[float]) -> str:
    if p is None:
        return "nothing to judge yet"
    if p < 0.2:
        return f"no sign of pressure tactics ({p:.2f})"
    if p < 0.5:
        return f"some signs of pressure ({p:.2f})"
    return f"they seem to be pressuring me ({p:.2f})"


def _days(x: Optional[float]) -> str:
    return "none yet" if x is None else f"{x:g} days"


def evaluation_line(read: Dict, pressure: Optional[float], role: str, my_last: Optional[float],
                    their_last: Optional[float], target: float, direction: str) -> str:
    """One private line, from this side's own state only."""
    if read["label"] in ("none",):
        how = "they have not spoken yet"
    elif read["label"] == "unparsed":
        how = "I could not read their emotion"
    else:
        how = f"they sound {read['label']}"
        if read.get("confidence") is not None:
            how += f" ({read['confidence']:.0%} sure)"
        if read.get("second") and read["second"][1] >= 0.15:
            how += f", with some {read['second'][0]} ({read['second'][1]:.0%})"
    if their_last is None:
        stand = f"my target is {target:g} days"
    else:
        diff = their_last - target
        better = (diff < 0) if direction == "lower_is_better" else (diff > 0)
        rel = "exactly my target" if diff == 0 else \
            f"{abs(diff):g} days {'better' if better else 'worse'} than my target of {target:g}"
        stand = f"me {_days(my_last)} vs them {_days(their_last)}; their position is {rel}"
    return f"Private read (only you see this): {how}; pressure: {pressure_words(pressure)}. Where I stand: {stand}."
