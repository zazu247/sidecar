"""
Live feed: what the characters say and feel, as it happens.

The match runner, the inbox and the orchestrator append one JSON object per
event to a single JSON Lines file. ``scripts/listen.py`` follows that file and
prints (or speaks) it. The feed is a one-way observer channel for the operator
on the host; no character ever reads it, so it does not cross the slot
isolation rules (CLAUDE.md section 3).

Event kinds written today:

    run_start     a match schedule or orchestrated task begins (carries the cast)
    hoah          the situation HOAH supplied for the next match: its speech,
                  the emotional query, and the skill card kind if one is played
    match_start   two characters sit down for one match
    turn          one character's turn: words, emotion, read of the other side,
                  private evaluation line
    match_end     agreement, scores
    message       the operator's message was delivered to a character
    reply         that character's in-character reply to the message
    orch_*        orchestrator steps (split, part, judge, learn, final)
    run_end       the schedule or task is over

Every event has ``ts`` (UTC ISO-8601), ``kind`` and ``run``. The location is
``$SIDECAR_FEED`` if set, else ``experiments/live/feed.jsonl`` (gitignored).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import threading
from typing import Any, Dict, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PATH = os.path.join(_ROOT, "experiments", "live", "feed.jsonl")
ENV_VAR = "SIDECAR_FEED"

# A turn's spoken text is capped in the feed so one runaway reply cannot flood
# the listener; the full text stays in the match JSON.
MAX_TEXT_CHARS = 2000


def feed_path(path: Optional[str] = None) -> str:
    """The feed file: the argument, else $SIDECAR_FEED, else the default."""
    return path or os.environ.get(ENV_VAR) or DEFAULT_PATH


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class Feed:
    """Append-only JSON Lines writer, safe to share between threads.

    Each event is written with a single ``write`` call and flushed, so a reader
    tailing the file never sees half an event from this process.
    """

    def __init__(self, run_id: str, path: Optional[str] = None) -> None:
        self.run_id = run_id
        self.path = feed_path(path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._lock = threading.Lock()

    def emit(self, kind: str, **fields: Any) -> Dict[str, Any]:
        event = {"ts": _now(), "kind": kind, "run": self.run_id, **fields}
        line = json.dumps(event, ensure_ascii=False, default=str) + "\n"
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
        return event

    def turn(self, match_id: str, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Emit one turn of a character match (``entry`` is play_match's turn dict)."""
        read = entry.get("opp_read") or {}
        text = entry.get("text") or ""
        return self.emit(
            "turn",
            match=match_id,
            turn=entry.get("turn"),
            node=entry.get("node"),
            character=entry.get("character"),
            role=entry.get("role"),
            emotion=entry.get("emotion_name") or entry.get("emotion"),
            emotion_confidence=entry.get("emotion_confidence"),
            read=read.get("label"),
            read_confidence=read.get("confidence"),
            pressure=entry.get("opp_manip_read"),
            move=entry.get("move"),
            offer=entry.get("offer"),
            text=text[:MAX_TEXT_CHARS],
            thought=entry.get("evaluation"),
            calibration=entry.get("calibration"),
            speech_card=entry.get("speech_card"),
        )


class NullFeed(Feed):
    """A feed that writes nothing (tests, or --no-feed)."""

    def __init__(self, run_id: str = "") -> None:  # noqa: D401 - no file is opened
        self.run_id = run_id
        self.path = os.devnull
        self._lock = threading.Lock()

    def emit(self, kind: str, **fields: Any) -> Dict[str, Any]:
        return {"kind": kind, "run": self.run_id, **fields}
