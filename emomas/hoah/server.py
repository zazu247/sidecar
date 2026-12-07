"""
HOAH MCP server: one tool, HOAH, that hands out situation cards with skills.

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
                  output: str = "speech") -> Dict[str, Any]:
        try:
            queue = cardlib.slot_queue(slot, self.cards, self.queues, tier=tier)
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


class HoahServer:
    """MCP request handling, transport-free (the stdio loop and the in-process
    client both call `handle`)."""

    def __init__(self, backend: Optional[Any] = None):
        self.backend = backend or LibraryBackend()

    def tool(self) -> Dict[str, Any]:
        return {"name": TOOL_NAME, "title": "HOAH situation supplier",
                "description": TOOL_DESCRIPTION, "inputSchema": INPUT_SCHEMA}

    def call(self, args: Dict[str, Any]) -> Dict[str, Any]:
        a = check_arguments(args)
        return self.backend.situation(a["slot"], a["draw"], a["tier"], a["exclude"],
                                      a["query"], a["output"])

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
                       "instructions": "Call HOAH with the opening slot and its draw count to get "
                                       "the next negotiation situation card and its skills."})
        if method == "ping":
            return ok({})
        if method == "tools/list":
            return ok({"tools": [self.tool()]})
        if method == "tools/call":
            if params.get("name") != TOOL_NAME:
                return err(-32602, f"unknown tool {params.get('name')!r}")
            try:
                payload = self.call(params.get("arguments") or {})
            except HoahError as e:           # a tool error the caller can read
                return ok({"isError": True, "content": [{"type": "text", "text": str(e)}]})
            return ok({"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                       "structuredContent": payload, "isError": False})
        return err(-32601, f"method not found: {method}")


def serve_stdio(server: HoahServer, stdin=None, stdout=None,
                log: Callable[[str], None] = lambda s: print(s, file=sys.stderr, flush=True)) -> None:
    """Newline-delimited JSON-RPC over stdio until EOF. Logs go to stderr only."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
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
