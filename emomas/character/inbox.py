"""
Operator messages to a character, delivered between cycles.

A message is a note from the operator (Addi) to ONE character in ONE slot. It is
stored in that character's own state folder, so it obeys the same isolation as
the rest of its state (CLAUDE.md section 6c): no other slot reads it.

    mem_banks/<slot>/<character_id>/inbox.jsonl      messages posted (append-only)
    mem_banks/<slot>/<character_id>/delivered.jsonl  which were delivered, when, the reply

A "cycle" is one unit of work the character takes part in: a character match,
or its part of an orchestrated task. At the start of its next cycle the
character receives every unread message:

1. it replies once, in character (one stateless call; the reply goes to the
   live feed and to delivered.jsonl), and
2. the messages are added to its system message for that whole cycle, under
   "Message from your operator".

Both files are append-only, so posting while a run is in progress is safe: a
message posted mid-match waits for that character's next cycle. A reader skips
a line it cannot parse (the half-written last line of a post still in
progress, e.g. while OneDrive syncs the folder); that message is read whole at
the next cycle. Delivery holds a short lock file in the character's folder, so
two runs at once (a match and the orchestrator) cannot deliver the same
message twice: the second run delivers nothing this cycle. Operator
messages are the human "Hints" channel of CLAUDE.md section 3.4, the one input
that flows back into a pod.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

INBOX_FILE = "inbox.jsonl"
DELIVERED_FILE = "delivered.jsonl"
MAX_MESSAGE_CHARS = 1000
REPLY_MAX_TOKENS = 120
LOCK_FILE = "inbox.lock"
LOCK_STALE_SECONDS = 600   # a lock older than this is left over from a crashed run


class InboxError(ValueError):
    """A message is empty or too long."""


@dataclass(frozen=True)
class Message:
    id: str
    at: str
    sender: str
    text: str

    def as_dict(self) -> Dict[str, str]:
        return {"id": self.id, "at": self.at, "from": self.sender, "text": self.text}


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue                   # half-written line: the writer has not finished it
            if isinstance(row, dict) and "id" in row:
                rows.append(row)
    return rows


def _lock(mem_bank: str) -> bool:
    """Take the delivery lock in ``mem_bank``; False if another run holds it."""
    os.makedirs(mem_bank, exist_ok=True)
    path = os.path.join(mem_bank, LOCK_FILE)
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(path) > LOCK_STALE_SECONDS:
                    os.remove(path)        # stale: its run crashed mid-delivery
                    continue
            except OSError:
                pass
            return False
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(f"{os.getpid()} {_now()}\n")
        return True
    return False


def _unlock(mem_bank: str) -> None:
    try:
        os.remove(os.path.join(mem_bank, LOCK_FILE))
    except OSError:
        pass


def _append_jsonl(path: str, row: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def post(mem_bank: str, text: str, sender: str = "operator") -> Message:
    """Append a message to the inbox in ``mem_bank``; returns it."""
    text = (text or "").strip()
    if not text:
        raise InboxError("message is empty")
    if len(text) > MAX_MESSAGE_CHARS:
        raise InboxError(f"message is {len(text)} characters; the limit is {MAX_MESSAGE_CHARS}")
    msg = Message(uuid.uuid4().hex[:12], _now(), sender, text)
    _append_jsonl(os.path.join(mem_bank, INBOX_FILE), msg.as_dict())
    return msg


def unread(mem_bank: str) -> List[Message]:
    """Messages in ``mem_bank`` not yet delivered, oldest first."""
    done = {row["id"] for row in _read_jsonl(os.path.join(mem_bank, DELIVERED_FILE))}
    return [Message(r["id"], r["at"], r.get("from", "operator"), r["text"])
            for r in _read_jsonl(os.path.join(mem_bank, INBOX_FILE)) if r["id"] not in done]


def history(mem_bank: str) -> List[Dict[str, Any]]:
    """Every message with its delivery record (None while unread)."""
    delivered = {row["id"]: row for row in _read_jsonl(os.path.join(mem_bank, DELIVERED_FILE))}
    return [{**r, "delivery": delivered.get(r["id"])}
            for r in _read_jsonl(os.path.join(mem_bank, INBOX_FILE))]


def render_for_prompt(messages: List[str]) -> str:
    """The system-message section that carries delivered messages for one cycle."""
    if not messages:
        return ""
    lines = "\n".join(f"- {m}" for m in messages)
    return ("\n\n## Message from your operator (read between cycles)\n"
            "Your operator wrote to you before this cycle. Take it into account where it "
            "fits; it never overrides your hard rules.\n" + lines)


def deliver(character, chat, cycle_id: str, feed=None) -> List[str]:
    """Deliver ``character``'s unread messages at the start of ``cycle_id``.

    The character replies once (stateless call), the delivery is recorded, and
    the message texts are returned for that cycle's system message. Returns []
    when there is nothing to deliver, or when another run is delivering to this
    character right now; makes no model call in either case.
    """
    if not unread(character.mem_bank):
        return []
    if not _lock(character.mem_bank):
        return []                          # another run is delivering; ours wait for the next cycle
    try:
        return _deliver_locked(character, chat, cycle_id, feed)
    finally:
        _unlock(character.mem_bank)


def _deliver_locked(character, chat, cycle_id: str, feed=None) -> List[str]:
    pending = unread(character.mem_bank)   # re-read under the lock
    if not pending:
        return []
    texts = [m.text for m in pending]
    who = character.owner()
    if feed is not None:
        for m in pending:
            feed.emit("message", cycle=cycle_id, node=who["slot"], character=who["character_id"],
                      sender=m.sender, text=m.text)
    system = character.system_message([], None)
    user = ("Between cycles, your operator sent you this:\n\n"
            + "\n".join(f'"{t}"' for t in texts)
            + "\n\nReply to your operator in one to three sentences, in your own voice. "
              "Say how you will take it into the next cycle.")
    reply, _ = chat.complete(system, user, temperature=0.7, max_tokens=REPLY_MAX_TOKENS)
    for m in pending:
        _append_jsonl(os.path.join(character.mem_bank, DELIVERED_FILE),
                      {"id": m.id, "delivered_at": _now(), "cycle": cycle_id, "owner": who,
                       "reply": reply})
    if feed is not None:
        feed.emit("reply", cycle=cycle_id, node=who["slot"], character=who["character_id"],
                  text=reply)
    return texts


def resolve_mem_bank(root: str, target: str, cast: Dict[str, str]) -> List[Dict[str, str]]:
    """Map a target to the (slot, character_id, mem_bank) it addresses.

    ``target`` is ``all``, a slot (``a``, ``node_a``) or a character id seated in
    ``cast`` (slot -> character id). Raises InboxError if nothing matches.
    """
    t = target.strip().lower()
    if t == "all":
        slots = list(cast)
    elif t in cast:
        slots = [t]
    elif f"node_{t}" in cast:
        slots = [f"node_{t}"]
    else:
        slots = [s for s, cid in cast.items() if cid == t]
    if not slots:
        seated = ", ".join(f"{s}={c}" for s, c in cast.items())
        raise InboxError(f"no slot or seated character {target!r} (seated: {seated})")
    return [{"slot": s, "character_id": cast[s],
             "mem_bank": os.path.join(root, "mem_banks", s, cast[s])} for s in slots]


def latest_cast(feed_file: str) -> Optional[Dict[str, str]]:
    """The cast of the most recent run_start event in the feed, if any."""
    if not os.path.exists(feed_file):
        return None
    cast = None
    with open(feed_file, "r", encoding="utf-8") as fh:
        for line in fh:
            if '"run_start"' not in line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("kind") == "run_start" and isinstance(ev.get("cast"), dict):
                cast = ev["cast"]
    return cast
