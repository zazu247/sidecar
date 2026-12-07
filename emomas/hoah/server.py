"""
HOAH MCP server: the HOAH situation tool, and the character loop behind it.

Addi chose (2026-12-07) to define HOAH as a new MCP server in this repo. It
speaks MCP over stdio (newline-delimited JSON-RPC 2.0: initialize, tools/list,
tools/call, ping), so any MCP host can connect to it, and it needs no package
beyond PyYAML, so the self-tests run it in the bare CI venv.

    python scripts/hoah_server.py                  # stdio; what --hoah-cmd starts
    python scripts/hoah_server.py --cards DIR --skills FILE

Input: an emotional query and the output wanted, "speech" or "packets"
(Addi, 2026-12-07); see contract.py and render.py.

What it serves today: the card library (emomas/data/cards, the slot's own
queue from queues.yaml, in the same order slot_queue/pick_card use) plus the
skills from emomas/data/hoah/skills.yaml that fit the card's family. Swap
`LibraryBackend` for any backend that returns the same payload (contract.py).

Since Addi's 2026-12-07 follow-up ("migrate the whole character loop ... add
functions in the mcp api for verbose character logging"), the same server also
runs the character loop (`run_character_loop`, `character_loop_status`;
loop.py) and the verbose character log (`character_log_configure`,
`character_log_read`; charlog.py). Long runs go on a thread, so the server keeps
answering while the characters talk.

Like the verifier, it runs on the host outside the pods (CLAUDE.md §6c): it
holds no pod state, reads no mem_banks and never sees another slot's results.
"""

from __future__ import annotations

import json
import os
import sys
import zlib
from typing import Any, Callable, Dict, List, Optional

import yaml

from character import cards as cardlib

from . import render
from .contract import (CONTRACT_VERSION, INPUT_SCHEMA, TOOL_DESCRIPTION, TOOL_NAME, HoahError,
                       card_to_dict, check_arguments, parse_skill)

HERE = os.path.dirname(os.path.abspath(__file__))
SKILLS_FILE = os.path.normpath(os.path.join(HERE, "..", "data", "hoah", "skills.yaml"))
SERVER_NAME = "hoah"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
SKILLS_PER_SITUATION = 2


def load_skills(path: str = SKILLS_FILE) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or []
    out = []
    for d in data:
        parse_skill(d)                       # refuse a bad catalog at start-up
        out.append(d)
    return out


class LibraryBackend:
    """Serves the slot's queue from the card library, with fitting skills."""

    def __init__(self, cards_dir: str = cardlib.CARDS_DIR, skills_file: str = SKILLS_FILE):
        self.cards = cardlib.load_all(cards_dir)
        self.queues = cardlib.read_queues(os.path.join(cards_dir, "queues.yaml"))
        self.skills = load_skills(skills_file)

    def skills_for(self, family: str, key: str) -> List[Dict[str, Any]]:
        fit = [s for s in self.skills if "*" in s["families"] or family in s["families"]]
        if not fit:
            return []
        start = zlib.crc32(key.encode()) % len(fit)
        n = min(SKILLS_PER_SITUATION, len(fit))
        return [fit[(start + i) % len(fit)] for i in range(n)]

    def situation(self, slot: str, draw: int, tier: Optional[int] = None,
                  exclude: Optional[List[str]] = None, query: str = "neutral",
                  output: str = "speech", parties: int = 2) -> Dict[str, Any]:
        try:
            queue = cardlib.slot_queue(slot, self.cards, self.queues, tier=tier, parties=parties)
        except cardlib.CardError as e:
            raise HoahError(str(e)) from e
        ex = set(exclude or [])
        pool = [c for c in queue if c.id not in ex] or queue
        card = cardlib.pick_card(pool, draw)
        skills = self.skills_for(card.family, f"{card.id}:{draw}")
        if output == "packets":
            return {"contract": CONTRACT_VERSION, **render.packets(card, query, skills)}
        return {"contract": CONTRACT_VERSION, "output": "speech", "source": "hoah-library",
                "speech": render.speech(card, query, skills),
                "situation": card_to_dict(card), "skills": skills}


LOG_CONFIGURE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "enabled": {"type": "boolean", "description": "Turn verbose character logging on or off."},
        "characters": {"type": "array", "items": {"type": "string"},
                       "description": "'*' for all, or character ids and/or slots (node_a, b, c)."},
        "raw": {"type": "boolean", "description": "Also keep the raw model output."},
        "thoughts": {"type": "boolean", "description": "Also keep the private evaluation line."},
    },
    "additionalProperties": False,
}
LOG_READ_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "characters": {"type": "array", "items": {"type": "string"},
                       "description": "Filter: character ids and/or slots; default all."},
        "match": {"type": "string"}, "run": {"type": "string"},
        "since": {"type": "string", "description": "ISO-8601 UTC; records at or after it."},
        "limit": {"type": "integer", "minimum": 1, "maximum": 1000, "description": "Newest N; default 100."},
    },
    "additionalProperties": False,
}


class ToolError(ValueError):
    """A tool call the caller got wrong; returned as an MCP tool error."""


def _check(args: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(args, dict):
        raise ToolError("arguments must be an object")
    extra = set(args) - set(schema["properties"])
    if extra:
        raise ToolError(f"unknown arguments: {sorted(extra)}")
    for k, v in args.items():
        t = schema["properties"][k].get("type")
        ok = {"boolean": isinstance(v, bool),
              "string": isinstance(v, str),
              "integer": isinstance(v, int) and not isinstance(v, bool),
              "number": isinstance(v, (int, float)) and not isinstance(v, bool),
              "array": isinstance(v, list) and all(isinstance(x, str) for x in v)}.get(t, True)
        if not ok:
            raise ToolError(f"{k} must be {t}")
    return args


class HoahServer:
    """MCP request handling, transport-free (the stdio loop and the in-process
    client both call `handle`).

    Tools:
      HOAH                     a situation for an emotional query: speech or packets
      run_character_loop       run the character loop (one round by default)
      character_loop_status    progress and results of a loop run
      character_log_configure  verbose character logging: on/off, which characters
      character_log_read       read the logged generated text, all or some characters
    """

    def __init__(self, backend: Optional[Any] = None, loop=None, charlog=None):
        self.backend = backend or LibraryBackend()
        if loop is None:
            from .client import InProcessHoahClient
            from .loop import LoopRunner
            loop = LoopRunner(client_factory=lambda: InProcessHoahClient(self))
        self.loop = loop
        if charlog is None:
            from .charlog import CharacterLog
            charlog = CharacterLog()
        self.charlog = charlog

    def tools(self) -> List[Dict[str, Any]]:
        from .loop import LOOP_SCHEMA, STATUS_SCHEMA
        return [
            {"name": TOOL_NAME, "title": "HOAH situation supplier",
             "description": TOOL_DESCRIPTION, "inputSchema": INPUT_SCHEMA},
            {"name": "run_character_loop", "title": "Run the character loop",
             "description": "Run the negotiation character loop: one round is C->B, B->A, A->C on new "
                            "situations from HOAH. Starts in the background and returns a run_id "
                            "(wait=true blocks until it ends). One run at a time.",
             "inputSchema": LOOP_SCHEMA},
            {"name": "character_loop_status", "title": "Character loop status",
             "description": "Status, progress lines and per-match results of a loop run (default: latest).",
             "inputSchema": STATUS_SCHEMA},
            {"name": "character_log_configure", "title": "Verbose character logging",
             "description": "Turn verbose logging of the characters' generated text on or off, for all "
                            "characters ('*') or chosen ones (ids or slots); optionally keep raw output "
                            "and private evaluation lines. Returns the active config.",
             "inputSchema": LOG_CONFIGURE_SCHEMA},
            {"name": "character_log_read", "title": "Read the character log",
             "description": "Read the logged generated text, whole, for all or some characters, "
                            "optionally one match, one run, or since a time.",
             "inputSchema": LOG_READ_SCHEMA},
        ]

    def call(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """The HOAH tool."""
        a = check_arguments(args)
        kw = {"parties": a["parties"]} if a["parties"] != 2 else {}
        return self.backend.situation(a["slot"], a["draw"], a["tier"], a["exclude"],
                                      a["query"], a["output"], **kw)

    def call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        from .loop import LOOP_SCHEMA, STATUS_SCHEMA, LoopError
        args = args or {}
        try:
            if name == TOOL_NAME:
                return self.call(args)
            if name == "run_character_loop":
                _check(args, LOOP_SCHEMA)
                return self.loop.start(args)
            if name == "character_loop_status":
                _check(args, STATUS_SCHEMA)
                return self.loop.status(args.get("run_id", ""), args.get("progress_lines", 20))
            if name == "character_log_configure":
                _check(args, LOG_CONFIGURE_SCHEMA)
                return {"config": self.charlog.configure(**args), "log": self.charlog.path}
            if name == "character_log_read":
                _check(args, LOG_READ_SCHEMA)
                recs = self.charlog.read(**args)
                return {"config": self.charlog.config(), "count": len(recs), "records": recs}
        except LoopError as e:
            raise ToolError(str(e)) from e
        raise KeyError(name)

    def handle(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """One JSON-RPC message in, one response out (None for notifications)."""
        mid, method = msg.get("id"), msg.get("method")
        if mid is None:                      # notification (e.g. notifications/initialized)
            return None

        def ok(result):
            return {"jsonrpc": "2.0", "id": mid, "result": result}

        def err(code, message):
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}

        params = msg.get("params") or {}
        if method == "initialize":
            want = params.get("protocolVersion")
            ver = want if want in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
            return ok({"protocolVersion": ver, "capabilities": {"tools": {"listChanged": False}},
                       "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                       "instructions": "Call HOAH with an emotional query, the opening slot and its "
                                       "draw count for the next negotiation situation (speech or "
                                       "packets). run_character_loop runs the character loop; "
                                       "character_log_configure / character_log_read give verbose "
                                       "logs of what the characters say."})
        if method == "ping":
            return ok({})
        if method == "tools/list":
            return ok({"tools": self.tools()})
        if method == "tools/call":
            name = params.get("name")
            try:
                payload = self.call_tool(name, params.get("arguments") or {})
            except KeyError:
                return err(-32602, f"unknown tool {name!r}")
            except (HoahError, ToolError) as e:      # a tool error the caller can read
                return ok({"isError": True, "content": [{"type": "text", "text": str(e)}]})
            return ok({"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False,
                                                                       default=str)}],
                       "structuredContent": payload, "isError": False})
        return err(-32601, f"method not found: {method}")


def serve_stdio(server: HoahServer, stdin=None, stdout=None,
                log: Callable[[str], None] = lambda s: print(s, file=sys.stderr, flush=True)) -> None:
    """Newline-delimited JSON-RPC over stdio until EOF. Logs go to stderr only."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    if stdout is sys.stdout:
        # The protocol owns stdout: anything else the loop prints goes to stderr.
        sys.stdout = sys.stderr
    log(f"[hoah] serving tool {TOOL_NAME} ({CONTRACT_VERSION}) on stdio")
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            try:
                resp = server.handle(msg) if isinstance(msg, dict) else {
                    "jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}}
            except Exception as e:           # never crash the transport on one request
                resp = {"jsonrpc": "2.0", "id": msg.get("id"),
                        "error": {"code": -32603, "message": f"internal error: {e}"}}
        if resp is not None:
            stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            stdout.flush()
