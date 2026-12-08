"""
Private reflection -> LightMem (Addi, 2026-12-07: "tie private reflection
into memory").

Each turn a character already forms a private read of the moment (the
evaluation line: how the last speaker sounds, the pressure it reads, where it
stands against its own floor). Until now that read was thrown away after the
turn. This module keeps it, in the character's OWN decaying memory
(memory/lightmem.PodMemory), and feeds it back on later turns and rounds:

  after each turn   a short turn reflection: what I read, what I felt, what I
                    did (offer worth N of my points / accept / walk / no offer).
                    Buffered and embedded once, when the match closes.
  after each match  a match reflection: the outcome against my floor, my
                    reward, the best offer I was shown and when, the emotions
                    I used, and one rule-made lesson (held right / let a deal
                    worth N go / conceded to the floor / what worked).
  before each turn  recall: the top-k past reflections for this moment
                    (cosine * current strength, LightMem), only from EARLIER
                    matches, appended to the private evaluation line. Recalled
                    entries are reinforced (LightMem), unrecalled ones fade.

Rules kept:
  - Private: one store per slot AND character, at
    mem_banks/<slot>/<character>/reflection/ (lightmem.json, clock.json,
    reflections.jsonl), owner-stamped with character.owner(); another owner's
    file is refused (MemoryOwnershipError). Never relayed to another side,
    never in the RAG index (so it does not force index rebuilds), never in the
    dataset.
  - No extra model call: reflections are built from numbers the turn already
    has; the one stateless chat call per turn is unchanged. Embeddings use the
    character's own embedder (documents for storing, query for recall), and
    each embedder is its own LightMem space, so a change of embedder never
    compares mixed vectors (old entries just fade).
  - Decay is in TURNS this character has spoken (the LightMem clock), not wall
    time, so a long pause between runs does not erase memory.
  - No scoring or learning math changes: it only adds text to the character's
    own private prompt line.
Switch: on by default for character matches; --no-reflection-memory or
EMOMAS_REFLECTION_MEMORY=0 turns it off.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from memory.lightmem import PodMemory, Recalled

ENV = "EMOMAS_REFLECTION_MEMORY"
HALF_LIFE_TURNS = float(os.environ.get("EMOMAS_REFLECTION_HALF_LIFE", "90"))
RECALL_K = int(os.environ.get("EMOMAS_REFLECTION_K", "2"))
MIN_COSINE = 0.15
CAPACITY = 2000
TURN_STRENGTH = 0.5
MATCH_STRENGTH = 1.0
LESSON_BONUS = 0.5          # wins and let-go deals are remembered longer
MAX_TEXT = 400


def enabled_by_env(default: bool = True) -> bool:
    v = os.environ.get(ENV)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "no", "off", "")


class ReflectionMemory:
    """One character's private reflections, in its own LightMem store."""

    def __init__(self, character, embedder, half_life: float = HALF_LIFE_TURNS,
                 k: int = RECALL_K, min_cosine: float = MIN_COSINE):
        self.ch, self.embedder = character, embedder
        self.k, self.min_cosine = k, min_cosine
        self.dir = os.path.join(character.mem_bank, "reflection")
        self.store_path = os.path.join(self.dir, "lightmem.json")
        self.clock_path = os.path.join(self.dir, "clock.json")
        self.log_path = os.path.join(self.dir, "reflections.jsonl")
        self.turns = self._load_clock()
        self.mem = PodMemory.open(self.store_path, character.node_id, owner=character.owner(),
                                  half_life=half_life, prune_below=0.05, capacity=CAPACITY,
                                  clock=lambda: float(self.turns))
        self._pending: List[Dict[str, Any]] = []

    # ------------------------------------------------------------ clock
    def _load_clock(self) -> int:
        if not os.path.exists(self.clock_path):
            return 0
        with open(self.clock_path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        self.ch.check_owner(doc.get("owner"), self.clock_path)
        return int(doc.get("turns", 0))

    def _save(self) -> None:
        os.makedirs(self.dir, exist_ok=True)
        self.mem.save(self.store_path)
        tmp = self.clock_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"owner": self.ch.owner(), "turns": self.turns}, fh)
        os.replace(tmp, self.clock_path)

    @property
    def space(self) -> str:
        return f"reflection:{self.embedder.id}"

    def __len__(self) -> int:
        return len(self.mem)

    # ------------------------------------------------------------ recall
    def recall(self, query: str, match_id: str, qvec: Optional[np.ndarray] = None) -> List[Recalled]:
        """Top-k reflections from EARLIER matches for this moment (reinforced)."""
        if not len(self.mem) or self.k <= 0:
            return []
        q = self.embedder.embed_query(query) if qvec is None else qvec
        hits = self.mem.recall(np.asarray(q, dtype=np.float32), k=self.k, space=self.space)
        return [h for h in hits if h.meta.get("match_id") != match_id and h.cosine >= self.min_cosine]

    @staticmethod
    def render(hits: List[Recalled]) -> str:
        if not hits:
            return ""
        lines = "\n".join(f"- {h.text}" for h in hits)
        return ("\nFrom your own past (private; only you remember this, use it only if it fits):\n"
                + lines)

    # ------------------------------------------------------------ write
    def note_turn(self, card, key: str, entry: Dict[str, Any]) -> None:
        """Buffer this turn's private reflection; stored when the match closes."""
        self.turns += 1
        cs = card.sides[key]
        move = entry.get("move")
        if move == "offer" and entry.get("package"):
            did = f"offered {entry.get('offer')} (worth {cs.score(entry['package']):g} to me)"
            if entry.get("supports"):
                did = f"backed the offer on the table (worth {cs.score(entry['package']):g} to me)"
        elif move == "accept":
            did = "accepted the offer on the table" + (
                f" (worth {cs.score(entry['package']):g} to me)" if entry.get("package") else "")
        elif move == "accept_below_floor":
            did = ("tried to accept an offer below my floor" + (
                f" (worth {cs.score(entry['package']):g} to me)" if entry.get("package") else "")
                + "; it was refused, I must not take less than my floor")
        elif move == "walk":
            did = "walked away"
        else:
            did = "made no offer"
        read = entry.get("opp_emotion") or "none"
        heard = "nobody had spoken" if read == "none" else f"the last speaker sounded {read}"
        p = entry.get("opp_manip_read")
        text = (f"{card.title}, turn {entry['turn']}, as the {cs.role} (floor {cs.reservation:g}): "
                f"{heard}" + (f", pressure {p:.2f}" if p is not None else "")
                + f"; I felt {entry.get('emotion_name', entry.get('emotion'))} and {did}.")
        self._pending.append({"kind": "turn", "text": text[:MAX_TEXT], "strength": TURN_STRENGTH,
                              "turn": entry["turn"]})

    def close_match(self, card, key: str, result: Dict[str, Any]) -> Optional[str]:
        """Write the match reflection and the buffered turn reflections, then save."""
        cs = card.sides[key]
        s = (result.get("scores") or {}).get(key, {})
        mine = [h for h in result["transcript"] if h["side"] == key]
        offers = [(cs.score(h["package"]), h["turn"], h["side"]) for h in result["transcript"]
                  if h["side"] != key and h.get("package")]
        best = max(offers, key=lambda o: (o[0], -o[1])) if offers else None
        emos = []
        for h in mine:
            name = h.get("emotion_name") or h.get("emotion")
            if name and name not in emos:
                emos.append(name)
        reward = s.get("reward", 0.0)
        strength = MATCH_STRENGTH
        if result["agreement"]:
            pts = s.get("points")
            end = f"deal at {pts:g} of my points (reward {reward:+.2f})"
            if reward > 0:
                lesson = "what I did worked; a deal above my floor is worth reaching for again"
                strength += LESSON_BONUS
            else:
                lesson = "I settled at or below my floor; hold firmer before agreeing"
        else:
            if result.get("walked_by") == key:
                end = "I walked away, no deal"
            elif result.get("walked_by"):
                end = f"the {card.sides[result['walked_by']].role} walked away, no deal"
            else:
                end = "the clock ran out, no deal"
            if best and best[0] > cs.reservation:
                lesson = (f"a deal worth {best[0]:g} to me (above my floor) was offered at turn "
                          f"{best[1]} and I let it go; take a good offer sooner")
                strength += LESSON_BONUS
            elif best:
                lesson = "no offer reached my floor, so holding out was right"
            else:
                lesson = "nobody made an offer I could value; put a concrete package down earlier"
        shown = (f" Best offer I was shown: {best[0]:g} points, turn {best[1]}, from the "
                 f"{card.sides[best[2]].role}." if best else "")
        text = (f"{card.title} ({card.family}, tier {card.tier}) as the {cs.role}, floor "
                f"{cs.reservation:g}: {end}.{shown} I felt {', '.join(emos) or 'nothing recorded'}. "
                f"Lesson: {lesson}.")[:MAX_TEXT]
        rows = list(self._pending) + [{"kind": "match", "text": text, "strength": strength}]
        self._pending = []
        vecs = self.embedder.embed_documents([r["text"] for r in rows])
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
        log = []
        for r, v in zip(rows, vecs):
            meta = {"kind": r["kind"], "match_id": result["match_id"], "card": card.id,
                    "role": cs.role, "turn": r.get("turn"), "reward": reward if r["kind"] == "match" else None}
            eid = self.mem.add(v, r["text"], meta, strength=r["strength"], space=self.space)
            log.append({"id": eid, "at": stamp, "clock": self.turns, "owner": self.ch.owner(),
                        "strength": r["strength"], "text": r["text"], **meta})
        self._save()
        os.makedirs(self.dir, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            for row in log:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return text


def open_for(character, embedder, enabled: Optional[bool] = None) -> Optional[ReflectionMemory]:
    """The character's reflection memory, or None when switched off."""
    if enabled is None:
        enabled = enabled_by_env()
    return ReflectionMemory(character, embedder) if enabled else None


def render(hits: List[Recalled]) -> str:
    """The recalled reflections as an addition to the private evaluation line."""
    return ReflectionMemory.render(hits)
