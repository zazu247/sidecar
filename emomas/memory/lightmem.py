"""
LightMem-style decaying memory, one store per pod (CLAUDE.md §4 "Character
memory", kept apart from EmoMAS policy weights).

Each entry: (vector, text, metadata, created, strength, hits, space).

  decay       strength(t) = s0 * 0.5 ** ((t - stamp) / half_life). Lazy: computed
              on read from the injectable clock, nothing ticks in the background.
              half_life is in clock units, so a turn-counter clock gives turn decay.
  reinforce   every entry returned by recall() gets strength(now) + reinforce
              (capped at max_strength) and a new stamp.
  prune       entries whose current strength is below prune_below are dropped.
              prune_below=0 keeps every entry (they only fade).
  capacity    over `capacity`, the weakest entries (then the oldest) are evicted.
  recall      score = cosine(query, entry) * current strength, top-k, only
              against entries of the same `space` (vectors from different
              encoders are never compared; a fallback encoder tags its own space).
  consolidate merges near-duplicates (cosine > dup_threshold, same space): the
              strength-weighted mean vector, summed strength (capped), the
              stronger entry's text and metadata, the merged ids recorded.

Isolation: one PodMemory per pod. Nothing is shared between instances (no
class-level state, no default mutable arguments); vectors and metadata are
copied on the way in and on the way out. A saved store is stamped with its
owner and load() refuses another owner's file (MemoryOwnershipError).
"""

import copy
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

FORMAT = "lightmem/1"
RAW_SPACE = "raw"


class MemoryOwnershipError(PermissionError):
    """A memory file belongs to a different pod / owner."""


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0.0 else v


@dataclass
class MemoryEntry:
    id: int
    vector: np.ndarray
    text: str
    meta: Dict[str, Any]
    created: float
    stamp: float              # time at which `strength` was last set
    strength: float           # strength at `stamp`
    hits: int = 0
    space: str = RAW_SPACE


@dataclass
class Recalled:
    id: int
    text: str
    meta: Dict[str, Any]
    score: float              # cosine * strength (before reinforcement)
    cosine: float
    strength: float           # current strength before reinforcement
    vector: np.ndarray = field(repr=False)


class PodMemory:
    def __init__(self, pod_id: str, *, owner: Optional[Dict[str, Any]] = None,
                 half_life: Optional[float] = 7 * 24 * 3600.0,
                 prune_below: float = 0.05,
                 capacity: Optional[int] = 10000,
                 reinforce: float = 0.5,
                 max_strength: float = 5.0,
                 dup_threshold: float = 0.95,
                 merge_on_add: bool = False,
                 clock: Callable[[], float] = time.time,
                 encoder: Any = None):
        if not pod_id:
            raise ValueError("pod_id is required")
        if half_life is not None and half_life <= 0:
            raise ValueError("half_life must be > 0 (or None for no decay)")
        if capacity is not None and capacity < 1:
            raise ValueError("capacity must be >= 1 (or None)")
        self.pod_id = pod_id
        self.owner = dict(owner) if owner else {"pod": pod_id}
        self.half_life = half_life
        self.prune_below = float(prune_below)
        self.capacity = capacity
        self.reinforce = float(reinforce)
        self.max_strength = float(max_strength)
        self.dup_threshold = float(dup_threshold)
        self.merge_on_add = merge_on_add
        self.clock = clock
        self.encoder = encoder          # optional RingEncoder for remember()/recall(text)
        self._entries: Dict[int, MemoryEntry] = {}
        self._next_id = 1
        self.evicted = 0
        self.pruned = 0

    # ------------------------------------------------------------ strength
    def strength_of(self, e: MemoryEntry, now: Optional[float] = None) -> float:
        if self.half_life is None:
            return e.strength
        now = self.clock() if now is None else now
        dt = max(0.0, now - e.stamp)
        return e.strength * math.pow(0.5, dt / self.half_life)

    def __len__(self) -> int:
        return len(self._entries)

    def entries(self) -> List[MemoryEntry]:
        """Deep copies (mutating them does not touch the store)."""
        return [copy.deepcopy(e) for e in self._entries.values()]

    # ------------------------------------------------------------ write
    def add(self, vector: Union[np.ndarray, Sequence[float]], text: str = "",
            meta: Optional[Dict[str, Any]] = None, strength: float = 1.0,
            space: str = RAW_SPACE) -> int:
        """Store a vector (copied, unit-normalised). Returns its id (or, with
        merge_on_add, the id of the near-duplicate it reinforced)."""
        v = np.array(vector, dtype=np.float32, copy=True).reshape(-1)
        if v.size == 0 or not np.isfinite(v).all():
            raise ValueError("memory vector must be non-empty and finite")
        v = _unit(v)
        now = self.clock()
        if self.merge_on_add:
            best = self._nearest(v, space)
            if best is not None and best[1] > self.dup_threshold:
                e = self._entries[best[0]]
                e.strength = min(self.max_strength, self.strength_of(e, now) + float(strength))
                e.stamp = now
                e.hits += 1
                return e.id
        eid = self._next_id
        self._next_id += 1
        self._entries[eid] = MemoryEntry(eid, v, str(text), copy.deepcopy(meta or {}),
                                         now, now, float(strength), 0, space)
        self.maintain(now)
        return eid

    def remember(self, text: str, meta: Optional[Dict[str, Any]] = None,
                 strength: float = 1.0) -> int:
        vec, space = self._encode(text)
        return self.add(vec, text, meta, strength, space)

    def forget(self, eid: int) -> bool:
        return self._entries.pop(eid, None) is not None

    # ------------------------------------------------------------ maintenance
    def prune(self, now: Optional[float] = None) -> int:
        now = self.clock() if now is None else now
        dead = [i for i, e in self._entries.items()
                if self.strength_of(e, now) < self.prune_below]
        for i in dead:
            del self._entries[i]
        self.pruned += len(dead)
        return len(dead)

    def maintain(self, now: Optional[float] = None) -> None:
        now = self.clock() if now is None else now
        self.prune(now)
        if self.capacity is not None and len(self._entries) > self.capacity:
            order = sorted(self._entries.values(),
                           key=lambda e: (self.strength_of(e, now), e.stamp, e.id))
            for e in order[:len(self._entries) - self.capacity]:
                del self._entries[e.id]
                self.evicted += 1

    def consolidate(self, threshold: Optional[float] = None) -> int:
        """Merge near-duplicates (same space, cosine > threshold). Returns merges."""
        thr = self.dup_threshold if threshold is None else float(threshold)
        now = self.clock()
        order = sorted(self._entries.values(), key=lambda e: -self.strength_of(e, now))
        kept: List[MemoryEntry] = []
        merged = 0
        for e in order:
            s_e = self.strength_of(e, now)
            target = None
            for k in kept:
                if (k.space == e.space and k.vector.shape == e.vector.shape
                        and float(k.vector @ e.vector) > thr):
                    target = k
                    break
            if target is None:
                kept.append(e)
                continue
            s_t = self.strength_of(target, now)
            target.vector = _unit((s_t * target.vector + s_e * e.vector).astype(np.float32))
            target.strength = min(self.max_strength, s_t + s_e)
            target.stamp = now
            target.hits += e.hits
            target.created = min(target.created, e.created)
            target.meta.setdefault("merged_ids", []).append(e.id)
            del self._entries[e.id]
            merged += 1
        return merged

    # ------------------------------------------------------------ read
    def _encode(self, text: str):
        if self.encoder is None:
            raise ValueError("this PodMemory has no encoder; pass vectors instead")
        vec, space = self.encoder.encode_tagged(text)
        return vec, space

    def _nearest(self, v: np.ndarray, space: str):
        best = None
        for e in self._entries.values():
            if e.space == space and e.vector.shape == v.shape:
                c = float(e.vector @ v)
                if best is None or c > best[1]:
                    best = (e.id, c)
        return best

    def recall(self, query: Union[str, np.ndarray, Sequence[float]], k: int = 5,
               space: Optional[str] = None, reinforce: bool = True) -> List[Recalled]:
        """Top-k by cosine * current strength. A text query needs an encoder (and
        searches the space that encoder actually produced); a vector query
        searches `space` (default RAW_SPACE)."""
        if isinstance(query, str):
            q, q_space = self._encode(query)
        else:
            q, q_space = query, RAW_SPACE
        if space is not None:
            q_space = space
        q = _unit(np.array(q, dtype=np.float32, copy=True).reshape(-1))
        now = self.clock()
        self.prune(now)
        scored = []
        for e in self._entries.values():
            if e.space != q_space or e.vector.shape != q.shape:
                continue
            s = self.strength_of(e, now)
            c = float(e.vector @ q)
            scored.append((c * s, c, s, e))
        scored.sort(key=lambda t: (-t[0], -t[2], t[3].id))
        out = []
        for score, c, s, e in scored[:max(0, k)]:
            out.append(Recalled(e.id, e.text, copy.deepcopy(e.meta), score, c, s, e.vector.copy()))
            if reinforce:
                e.strength = min(self.max_strength, s + self.reinforce)
                e.stamp = now
                e.hits += 1
        return out

    # ------------------------------------------------------------ persistence
    def save(self, path: str) -> None:
        doc = {"format": FORMAT, "owner": self.owner, "next_id": self._next_id,
               "entries": [{"id": e.id, "vector": [float(x) for x in e.vector],
                            "text": e.text, "meta": e.meta, "created": e.created,
                            "stamp": e.stamp, "strength": e.strength, "hits": e.hits,
                            "space": e.space} for e in self._entries.values()]}
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str, pod_id: str, owner: Optional[Dict[str, Any]] = None,
             **kw) -> "PodMemory":
        """Open a saved store; it must belong to this owner (default {"pod": pod_id})."""
        mem = cls(pod_id, owner=owner, **kw)
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        if doc.get("format") != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} file")
        if doc.get("owner") != mem.owner:
            raise MemoryOwnershipError(f"{path} belongs to {doc.get('owner')}, not {mem.owner}; "
                                       f"refusing to load another pod's memory")
        for r in doc["entries"]:
            mem._entries[int(r["id"])] = MemoryEntry(
                int(r["id"]), np.asarray(r["vector"], dtype=np.float32), r["text"], r["meta"],
                float(r["created"]), float(r["stamp"]), float(r["strength"]), int(r["hits"]),
                r["space"])
        mem._next_id = int(doc.get("next_id", max(mem._entries, default=0) + 1))
        return mem

    @classmethod
    def open(cls, path: str, pod_id: str, owner: Optional[Dict[str, Any]] = None,
             **kw) -> "PodMemory":
        """load() if the file exists, else a fresh store for this owner."""
        if os.path.exists(path):
            return cls.load(path, pod_id, owner=owner, **kw)
        return cls(pod_id, owner=owner, **kw)
