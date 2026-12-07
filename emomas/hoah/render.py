"""
HOAH's two outputs for one situation and one emotional query (Addi, 2026-12-07).

speech   the situation told in words, in the emotional register of the query:
         its dominant Ekman class picks the opening line. Public facts only
         (title, world, issues, clock, skill levers): never a side's points,
         reservation, brief or secret.
packets  low-coherency embedding packets, numbers only. Each public fact of the
         situation (and the query itself, first) is encoded split-slice like
         the ring (CLAUDE.md §5): 505 semantic dims + 7 Ekman floats,
         concatenated, never summed. Packets are kept greedily so that the
         mutual coherence of their semantic slices,
             mu = max_{i != j} |cos(s_i, s_j)|,
         stays at or below MU_MAX: a near-duplicate fact adds no packet, so
         every packet carries something the others do not. The packet set's mu
         is returned with it. Encoder: the deterministic AffectEncoder
         (encoders/affect.py), so the same query and situation always give the
         same bytes.
"""

from __future__ import annotations

import base64
from typing import Any, Dict, List, Sequence

import numpy as np

from character.cards import Card
from encoders.affect import AffectEncoder
from encoders.base import AFFECT_DIM, EKMAN_LABELS, RING_DIM

MU_MAX = 0.35
MAX_PACKETS = 16

OPENERS = {
    "anger": "Listen, because this matters and I will not pretend it does not.",
    "disgust": "Some of this sits badly with me, but it still has to be settled.",
    "fear": "I will be honest: a lot rides on this, and it worries me.",
    "joy": "Here is a real chance to get something good done.",
    "neutral": "Here is the situation.",
    "sadness": "This one is heavy, and there is no easy way through it.",
    "surprise": "Something nobody expected has landed on the table.",
}

_encoder = AffectEncoder(dim=RING_DIM, affect_dim=AFFECT_DIM)


def query_emotion(query: str) -> Dict[str, Any]:
    e = _encoder.ekman(query)
    top = int(np.argmax(e))
    # a tie with neutral (no emotion words) reads as neutral
    label = EKMAN_LABELS[top] if e[top] > e[EKMAN_LABELS.index("neutral")] else "neutral"
    return {"emotion": label, "ekman": [round(float(x), 4) for x in e]}


def _join(names: Sequence[str]) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def speech(card: Card, query: str, skills: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    em = query_emotion(query)
    issues = [f"{i.name.rstrip('.')} ({' / '.join(i.label(k) for k in range(len(i.options)))})"
              for i in card.issues]
    parts = [OPENERS[em["emotion"]], f"{card.title}.", card.world,
             f"What has to be settled: {_join(issues)}.",
             f"The {card.sides['opener'].role} and the {card.sides['responder'].role} "
             f"have {card.turns} turns to reach a deal."]
    levers = [str(s.get("lever", "")).rstrip(".") for s in skills if s.get("lever")]
    if levers:
        parts.append("Ways through that others have used: " + "; ".join(levers) + ".")
    return {"text": " ".join(p.strip() for p in parts if p.strip()), **em}


def public_facts(card: Card, skills: Sequence[Dict[str, Any]] = ()) -> List[str]:
    facts = [f"{card.title}. {card.world}"]
    facts += [f"{i.name}: {', '.join(i.label(k) for k in range(len(i.options)))}" for i in card.issues]
    facts += [e["text"] for e in card.events]
    facts += [str(s["lever"]) for s in skills if s.get("lever")]
    return facts


def _packet(seq: int, sem: np.ndarray, aff: np.ndarray) -> Dict[str, Any]:
    z = np.concatenate([sem.astype(np.float32), aff.astype(np.float32)])   # split-slice, never summed
    return {"seq": seq, "vector_dim": int(z.shape[0]),
            "z_out_fp16": base64.b64encode(z.astype(np.float16).tobytes()).decode("ascii"),
            "norm": round(float(np.linalg.norm(z)), 6)}


def coherence(sems: Sequence[np.ndarray]) -> float:
    if len(sems) < 2:
        return 0.0
    m = np.stack([s / (np.linalg.norm(s) or 1.0) for s in sems])
    g = np.abs(m @ m.T)
    np.fill_diagonal(g, 0.0)
    return float(g.max())


def packets(card: Card, query: str, skills: Sequence[Dict[str, Any]] = (),
            mu_max: float = MU_MAX, limit: int = MAX_PACKETS) -> Dict[str, Any]:
    kept_sem: List[np.ndarray] = []
    out: List[Dict[str, Any]] = []
    for text in [query] + public_facts(card, skills):
        sem, aff = _encoder.slices(text)
        if not np.any(sem):
            continue
        if kept_sem and coherence(kept_sem + [sem]) > mu_max:
            continue                      # too coherent with a packet already kept
        kept_sem.append(sem)
        out.append(_packet(len(out), sem, aff))
        if len(out) >= limit:
            break
    return {"output": "packets", "dim": RING_DIM, "affect_dim": AFFECT_DIM,
            "mu_max": mu_max, "coherence": round(coherence(kept_sem), 6), "packets": out}


def decode_packet(p: Dict[str, Any]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(p["z_out_fp16"]), dtype=np.float16).astype(np.float32)
