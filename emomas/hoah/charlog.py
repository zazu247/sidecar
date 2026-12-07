"""
Verbose character logging (Addi, 2026-12-07: "add functions in the mcp api for
verbose character logging that logs all or some characters generated text").

The live feed (character/feed.py) cuts each turn's words and keeps no raw model
output. This log keeps every word a selected character generates, untruncated:

    experiments/live/character_log.json    the switch: which characters, what to keep
    experiments/live/character_log.jsonl  one JSON line per generated text

(`$SIDECAR_CHARLOG_DIR` moves both; the folder is gitignored like the feed.)
The config is re-read on every write, so the MCP tool `character_log_configure`
can turn logging on, off or onto other characters while a loop is running.

    {"enabled": true, "characters": ["*"], "raw": false, "thoughts": false}

  characters  "*" = all, or character ids and/or slots (node_a, b, c)
  raw         also keep the model's raw output (before the move line is parsed)
  thoughts    also keep the private evaluation line the character was shown

Logged: match turns (`turn`) and in-character replies to operator messages
(`reply`). Like the feed, it is host-side and one-way: no character reads it.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, Iterable, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DEFAULT = {"enabled": False, "characters": ["*"], "raw": False, "thoughts": False}
SLOTS = ("node_a", "node_b", "node_c")


def log_dir(path: Optional[str] = None) -> str:
    return path or os.environ.get("SIDECAR_CHARLOG_DIR") or os.path.join(ROOT, "experiments", "live")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _norm_who(items: Iterable[str]) -> List[str]:
    out = []
    for w in items:
        w = str(w).strip().lower()
        if not w:
            continue
        if w in ("a", "b", "c"):
            w = f"node_{w}"
        out.append(w)
    return out or ["*"]


class CharacterLog:
    def __init__(self, directory: Optional[str] = None):
        self.dir = log_dir(directory)
        self.config_path = os.path.join(self.dir, "character_log.json")
        self.path = os.path.join(self.dir, "character_log.jsonl")
        self._lock = threading.Lock()

    # ---- config
    def config(self) -> Dict[str, Any]:
        try:
            with open(self.config_path, "r", encoding="utf-8") as fh:
                c = json.load(fh)
        except (OSError, ValueError):
            return dict(DEFAULT)
        return {**DEFAULT, **{k: c[k] for k in DEFAULT if k in c}}

    def configure(self, enabled: Optional[bool] = None, characters: Optional[List[str]] = None,
                  raw: Optional[bool] = None, thoughts: Optional[bool] = None) -> Dict[str, Any]:
        c = self.config()
        if enabled is not None:
            c["enabled"] = bool(enabled)
        if characters is not None:
            if isinstance(characters, str):
                characters = [characters]
            c["characters"] = _norm_who(characters)
        if raw is not None:
            c["raw"] = bool(raw)
        if thoughts is not None:
            c["thoughts"] = bool(thoughts)
        os.makedirs(self.dir, exist_ok=True)
        tmp = self.config_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(c, fh, indent=1)
        os.replace(tmp, self.config_path)
        return c

    @staticmethod
    def selects(cfg: Dict[str, Any], character: Optional[str], node: Optional[str]) -> bool:
        if not cfg.get("enabled"):
            return False
        who = cfg.get("characters") or ["*"]
        return "*" in who or (character or "").lower() in who or (node or "").lower() in who

    # ---- write
    def _write(self, rec: Dict[str, Any]) -> None:
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        os.makedirs(self.dir, exist_ok=True)
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()

    def turn(self, run: str, match_id: str, entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        cfg = self.config()
        if not self.selects(cfg, entry.get("character"), entry.get("node")):
            return None
        rec = {"ts": _now(), "kind": "turn", "run": run, "match": match_id, "turn": entry.get("turn"),
               "node": entry.get("node"), "character": entry.get("character"), "role": entry.get("role"),
               "emotion": entry.get("emotion_name") or entry.get("emotion"), "move": entry.get("move"),
               "offer": entry.get("offer"), "text": entry.get("text") or ""}
        if cfg.get("raw"):
            rec["raw"] = entry.get("raw")
        if cfg.get("thoughts"):
            rec["thought"] = entry.get("evaluation")
        self._write(rec)
        return rec

    def event(self, run: str, kind: str, fields: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        cfg = self.config()
        if kind != "reply" or not self.selects(cfg, fields.get("character"), fields.get("node")):
            return None
        rec = {"ts": _now(), "kind": kind, "run": run, "match": fields.get("cycle"),
               "node": fields.get("node"), "character": fields.get("character"),
               "text": fields.get("text") or ""}
        self._write(rec)
        return rec

    # ---- read
    def read(self, characters: Optional[List[str]] = None, match: str = "", run: str = "",
             since: str = "", limit: int = 100) -> List[Dict[str, Any]]:
        """Newest `limit` records (oldest first), filtered by character/slot, match, run,
        and ts >= since (ISO-8601 UTC)."""
        if not os.path.exists(self.path):
            return []
        who = _norm_who(characters) if characters else ["*"]
        out: List[Dict[str, Any]] = []
        with open(self.path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "*" not in who and (r.get("character") or "").lower() not in who \
                        and (r.get("node") or "").lower() not in who:
                    continue
                if match and r.get("match") != match:
                    continue
                if run and r.get("run") != run:
                    continue
                if since and str(r.get("ts", "")) < since:
                    continue
                out.append(r)
        return out[-max(1, int(limit)):]


class LoggingFeed:
    """Wraps a feed: everything goes to the feed as before, and the selected
    characters' generated text also goes, whole, to the character log."""

    def __init__(self, inner, log: Optional[CharacterLog] = None):
        self.inner = inner
        self.log = log or CharacterLog()
        self.run_id = getattr(inner, "run_id", "")
        self.path = getattr(inner, "path", "")

    def emit(self, kind: str, **fields: Any) -> Dict[str, Any]:
        ev = self.inner.emit(kind, **fields)
        self.log.event(self.run_id, kind, fields)
        return ev

    def turn(self, match_id: str, entry: Dict[str, Any]) -> Dict[str, Any]:
        ev = self.inner.turn(match_id, entry)
        self.log.turn(self.run_id, match_id, entry)
        return ev
