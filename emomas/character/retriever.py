"""
Per-character RAG index (one per node, never shared).

Sources, and only these:
  - the character's own notes:  <skills_dir>/*.md, chunked by heading/paragraph
  - the character's own wins:   <mem_bank>/wins.jsonl, and scenario_win rows of
                                its own dataset when a loader is passed (pods)
Stored in the character's own mem_bank (mem_banks/<slot>/<character_id>/):
  rag/vectors.npy   unit-length float32 matrix
  rag/chunks.json   the chunk texts and titles
  rag/manifest.json owner (slot, character_id, version), embedder id, dim, sources hash
Loading an index whose owner is not this slot+character+version raises OwnershipError;
an index built with another embedder or from changed sources is rebuilt.
"""

import glob
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from typing import List

import numpy as np

from .character import Character

MAX_CHARS = 600


@dataclass
class Note:
    title: str
    text: str
    source: str
    score: float = 0.0


def chunk_markdown(text: str, source: str) -> List[Note]:
    """One chunk per heading section; a section longer than MAX_CHARS is split
    at paragraph boundaries, and the parts get distinct titles."""
    title = os.path.splitext(os.path.basename(source))[0]
    sections, heading, paras = [], title, []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        if block.startswith("#"):
            if paras:
                sections.append((heading, paras))
            first, _, rest = block.partition("\n")
            heading, paras = first.lstrip("#").strip() or heading, []
            block = rest.strip()
            if not block:
                continue
        if block.lower().startswith(("status:", "_draft")):
            continue                                  # skip the draft banner
        paras.append(block)
    if paras:
        sections.append((heading, paras))

    notes: List[Note] = []
    for heading, paras in sections:
        parts, cur = [], ""
        for p in paras:
            while len(p) > MAX_CHARS:                 # one oversized paragraph
                if cur:
                    parts.append(cur)
                    cur = ""
                parts.append(p[:MAX_CHARS])
                p = p[MAX_CHARS:].strip()
            if cur and len(cur) + 2 + len(p) > MAX_CHARS:
                parts.append(cur)
                cur = p
            else:
                cur = f"{cur}\n\n{p}" if cur else p
        if cur:
            parts.append(cur)
        for i, part in enumerate(parts):
            suffix = f" ({i + 1}/{len(parts)})" if len(parts) > 1 else ""
            notes.append(Note(f"{title} / {heading}{suffix}", part, source))
    return notes


def win_note(w: dict) -> Note:
    text = (f"Won as {w.get('role')} ({w.get('scenario')}): agreed {w.get('agreed')} vs my target "
            f"{w.get('target')}, reward {w.get('reward')}. Emotions {w.get('emotions')}. "
            f"Line that worked: {w.get('key_line', '')}")
    return Note(f"win / {w.get('match_id', '?')}", text[:MAX_CHARS], "wins.jsonl")


def load_sources(ch: Character, loader=None) -> List[Note]:
    notes: List[Note] = []
    for path in sorted(glob.glob(os.path.join(ch.skills_dir, "*.md"))):
        with open(path, "r", encoding="utf-8") as fh:
            notes += chunk_markdown(fh.read(), os.path.basename(path))
    notes += [win_note(w) for w in ch.wins()]
    if loader is not None:                           # pod: own dataset's verified wins
        cur = loader.conn.cursor()
        cur.execute("SELECT global_id FROM emomas_master_dataset WHERE source_origin = "
                    f"{loader._ph} ORDER BY global_id", ("scenario_win",))
        ids = [r[0] for r in cur.fetchall()]
        loader._end_read()
        for gid in ids:
            row = loader.get(gid)
            if row is not None:
                notes.append(Note(f"dataset win / {gid}", row.text_blob()[:MAX_CHARS], "dataset"))
    return notes


def _hash(notes: List[Note]) -> str:
    h = hashlib.sha256()
    for n in notes:
        h.update(f"{n.source}\0{n.title}\0{n.text}\0".encode("utf-8"))
    return h.hexdigest()


class Retriever:
    def __init__(self, ch: Character, embedder, notes: List[Note], vectors: np.ndarray):
        self.ch, self.embedder, self.notes, self.vectors = ch, embedder, notes, vectors

    @property
    def node_id(self) -> str:
        return self.ch.node_id

    @staticmethod
    def _dir(ch: Character) -> str:
        return os.path.join(ch.mem_bank, "rag")

    @classmethod
    def build(cls, ch: Character, embedder, loader=None) -> "Retriever":
        notes = load_sources(ch, loader)
        vecs = (embedder.embed_documents([f"{n.title}\n{n.text}" for n in notes])
                if notes else np.zeros((0, embedder.dim or 1), np.float32))
        d = cls._dir(ch)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "vectors.npy"), vecs.astype(np.float32))
        with open(os.path.join(d, "chunks.json"), "w", encoding="utf-8") as fh:
            json.dump([n.__dict__ for n in notes], fh, ensure_ascii=False)
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump({"owner": ch.owner(), "embedder": embedder.id, "dim": int(vecs.shape[1]),
                       "n_chunks": len(notes), "sources_sha256": _hash(notes),
                       "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, fh, indent=1)
        return cls(ch, embedder, notes, vecs)

    @classmethod
    def load(cls, ch: Character, embedder, loader=None, rebuild_if_stale: bool = True) -> "Retriever":
        d = cls._dir(ch)
        mpath = os.path.join(d, "manifest.json")
        if not os.path.exists(mpath):
            return cls.build(ch, embedder, loader)
        with open(mpath, "r", encoding="utf-8") as fh:
            man = json.load(fh)
        ch.check_owner(man.get("owner"), f"RAG index in {d}")
        stale = (man.get("embedder") != embedder.id
                 or man.get("sources_sha256") != _hash(load_sources(ch, loader)))
        if stale:
            if not rebuild_if_stale:
                raise ValueError(f"index in {d} is stale for embedder {embedder.id}")
            return cls.build(ch, embedder, loader)
        with open(os.path.join(d, "chunks.json"), "r", encoding="utf-8") as fh:
            notes = [Note(**n) for n in json.load(fh)]
        return cls(ch, embedder, notes, np.load(os.path.join(d, "vectors.npy")))

    def search(self, query: str, k: int = 3, qvec=None) -> List[Note]:
        """Top-k notes; `qvec` reuses an embed_query() vector of the same query."""
        if not self.notes:
            return []
        q = self.embedder.embed_query(query) if qvec is None else qvec
        scores = self.vectors @ q                     # unit vectors -> cosine similarity
        top = np.argsort(-scores)[:k]
        return [Note(self.notes[i].title, self.notes[i].text, self.notes[i].source,
                     float(scores[i])) for i in top]
