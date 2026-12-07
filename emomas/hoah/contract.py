"""
The HOAH tool contract: what a match asks for and what HOAH must return.

HOAH is the MCP tool that supplies the situation for every character match
(Addi, 2026-12-07: "replace situation cards with a mcp api call ... call the
api tool HOAH"). Any MCP server that offers a tool named HOAH with this input
and output can back it; `emomas/hoah/server.py` is the one in this repo.

Addi, 2026-12-07: HOAH "is given an emotional query and gives out either as
speech or as low coherency embedding packets as the user requests."

Request (tool arguments):
    query    str (1..500 chars)                the emotional query: how the asker
                                               feels / what it is looking for
    output   "speech" | "packets"              what to give back (default speech)
    slot     "node_a" | "node_b" | "node_c"   the opener's slot (its own queue)
    draw     int >= 0                          how many situations it has opened with
    tier     1 | 2 | 3   (optional)            curriculum tier to draw from
    exclude  [card ids]  (optional)            situations not to return
    parties  2 | 3       (optional, default 2) sides of the situation: 3 for
                                               ring mode (one three-way
                                               negotiation per round)

Response to output="speech" (structuredContent, or JSON in the first text
content block):
    output     "speech"
    speech     {text, emotion, ekman[7]}: the situation told as speech in the
               query's emotional register (packets.py)
    situation  one situation card in the YAML card schema (cards.py), as a dict
    skills     [skill, ...]  negotiation skills this situation exercises:
                 name         lower_snake_case
                 description  one sentence
                 lever        the yes/no term the skill puts on the table
                 points       optional {opener: [no, yes], responder: [no, yes]}
                 prior        optional {alpha, beta} > 0
    source     optional string naming where the situation came from

Response to output="packets": numbers only, like the vector ring (CLAUDE.md §5):
    output     "packets"
    dim        512 (505 semantic + 7 Ekman, split-slice, never summed)
    coherence  mutual coherence of the packets' semantic slices, max |cos|
    packets    [{seq, vector_dim, z_out_fp16 (base64 fp16), norm}, ...]
No text, card id or skill crosses in packet mode, so a match cannot be played
from it; matches ask for speech. Packet mode is for an MCP caller (e.g. the
external tool orchestrator) that wants the situation as vectors.

A returned situation is checked with the same validator as a library card
(deal zone, tiers, points tables, no filler). If it fails, the match does not
play it: the caller falls back to the card library (source.py).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from character.cards import Card, CardError, parse_card, validate_card

TOOL_NAME = "HOAH"
CONTRACT_VERSION = "hoah/v1"
SLOTS = ("node_a", "node_b", "node_c")

INPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 500,
                  "description": "The emotional query: how the asker feels or what it seeks."},
        "output": {"type": "string", "enum": ["speech", "packets"], "default": "speech",
                   "description": "speech: the situation as words (and its card); "
                                  "packets: low-coherency embedding packets, numbers only."},
        "slot": {"type": "string", "enum": list(SLOTS),
                 "description": "The opening slot; HOAH serves that slot's own queue."},
        "draw": {"type": "integer", "minimum": 0,
                 "description": "How many situations this slot has opened with so far."},
        "tier": {"type": "integer", "enum": [1, 2, 3],
                 "description": "Optional curriculum tier (1 easy .. 3 hard)."},
        "exclude": {"type": "array", "items": {"type": "string"},
                    "description": "Situation ids not to return."},
        "parties": {"type": "integer", "enum": [2, 3], "default": 2,
                    "description": "Sides of the situation: 2 (pairwise match) or 3 (ring mode: "
                                   "one three-way negotiation per round)."},
    },
    "required": ["query", "slot", "draw"],
    "additionalProperties": False,
}

TOOL_DESCRIPTION = (
    "Given an emotional query, supplies the next negotiation situation for a character "
    "match, either as speech (words plus the situation card and the negotiation skills it "
    "exercises) or as low-coherency embedding packets (numbers only). Negotiation only.")
OUTPUTS = ("speech", "packets")
MAX_QUERY = 500

_SKILL_NAME = re.compile(r"^[a-z][a-z0-9_]{1,40}$")


class HoahError(RuntimeError):
    """HOAH could not be called, or returned something a match cannot play."""


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    lever: str
    points: Optional[Dict[str, Tuple[float, float]]] = None
    prior: Tuple[float, float] = (1.0, 1.0)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"name": self.name, "description": self.description,
                             "lever": self.lever, "prior": {"alpha": self.prior[0], "beta": self.prior[1]}}
        if self.points:
            d["points"] = {k: list(v) for k, v in self.points.items()}
        return d


@dataclass
class HoahResult:
    card: Card
    skills: List[Skill] = field(default_factory=list)
    source: str = ""
    speech: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)


def parse_skill(d: Dict[str, Any]) -> Skill:
    if not isinstance(d, dict):
        raise HoahError(f"skill must be an object, got {type(d).__name__}")
    name = str(d.get("name", "")).strip()
    if not _SKILL_NAME.match(name):
        raise HoahError(f"skill name {name!r} must be lower_snake_case")
    desc = " ".join(str(d.get("description", "")).split())
    lever = " ".join(str(d.get("lever", "")).split())
    if len(desc.split()) < 4 or len(lever.split()) < 4:
        raise HoahError(f"skill {name}: description and lever need at least 4 words each")
    pts = None
    if d.get("points") is not None:
        p = d["points"]
        try:
            pts = {k: (float(p[k][0]), float(p[k][1])) for k in ("opener", "responder")}
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise HoahError(f"skill {name}: points need opener and responder [no, yes]") from e
        if any(v < 0 for pair in pts.values() for v in pair):
            raise HoahError(f"skill {name}: negative lever points")
    pr = d.get("prior") or {}
    try:
        prior = (float(pr.get("alpha", 1.0)), float(pr.get("beta", 1.0)))
    except (TypeError, ValueError) as e:
        raise HoahError(f"skill {name}: prior must be numbers") from e
    if prior[0] <= 0 or prior[1] <= 0:
        raise HoahError(f"skill {name}: prior alpha and beta must be > 0")
    return Skill(name, desc, lever, pts, prior)


def tool_payload(result: Any) -> Dict[str, Any]:
    """The JSON object inside an MCP tools/call result (dict form)."""
    if not isinstance(result, dict):
        raise HoahError("HOAH returned no result object")
    if result.get("isError"):
        texts = [c.get("text", "") for c in result.get("content") or [] if isinstance(c, dict)]
        raise HoahError("HOAH reported an error: " + " ".join(texts)[:300])
    if isinstance(result.get("structuredContent"), dict):
        return result["structuredContent"]
    for c in result.get("content") or []:
        if isinstance(c, dict) and c.get("type") == "text":
            try:
                data = json.loads(c["text"])
            except (KeyError, ValueError) as e:
                raise HoahError("HOAH text content is not JSON") from e
            if isinstance(data, dict):
                return data
    raise HoahError("HOAH result has neither structuredContent nor JSON text")


def parse_response(payload: Dict[str, Any]) -> HoahResult:
    """Check a speech payload; raises HoahError unless the situation is playable."""
    if isinstance(payload, dict) and payload.get("output", "speech") != "speech":
        raise HoahError(f"HOAH returned {payload.get('output')!r} output; a match needs speech")
    if not isinstance(payload, dict) or not isinstance(payload.get("situation"), dict):
        raise HoahError("HOAH payload has no situation object")
    try:
        card = parse_card(payload["situation"], "")
    except (CardError, KeyError, TypeError, ValueError) as e:
        raise HoahError(f"HOAH situation does not parse as a card: {e}") from e
    probs = validate_card(card)
    if probs:
        raise HoahError(f"HOAH situation {card.id} is not playable: " + "; ".join(probs))
    skills = [parse_skill(s) for s in payload.get("skills") or []]
    if len({s.name for s in skills}) != len(skills):
        raise HoahError("HOAH returned the same skill twice")
    sp = payload.get("speech") or {}
    if not isinstance(sp, dict) or not str(sp.get("text", "")).strip():
        raise HoahError("HOAH speech payload has no speech text")
    return HoahResult(card, skills, str(payload.get("source", "")), sp, payload)


def check_arguments(args: Dict[str, Any]) -> Dict[str, Any]:
    """Validate tool arguments against INPUT_SCHEMA (server side)."""
    if not isinstance(args, dict):
        raise HoahError("arguments must be an object")
    extra = set(args) - set(INPUT_SCHEMA["properties"])
    if extra:
        raise HoahError(f"unknown arguments: {sorted(extra)}")
    q = args.get("query")
    if not isinstance(q, str) or not q.strip() or len(q) > MAX_QUERY:
        raise HoahError(f"query must be a non-empty string of at most {MAX_QUERY} characters")
    out = args.get("output", "speech")
    if out not in OUTPUTS:
        raise HoahError(f"output must be one of {OUTPUTS}")
    if args.get("slot") not in SLOTS:
        raise HoahError(f"slot must be one of {SLOTS}")
    draw = args.get("draw")
    if not isinstance(draw, int) or isinstance(draw, bool) or draw < 0:
        raise HoahError("draw must be an integer >= 0")
    tier = args.get("tier")
    if tier is not None and tier not in (1, 2, 3):
        raise HoahError("tier must be 1, 2 or 3")
    ex = args.get("exclude") or []
    if not isinstance(ex, list) or not all(isinstance(x, str) for x in ex):
        raise HoahError("exclude must be a list of ids")
    parties = args.get("parties", 2)
    if parties not in (2, 3) or isinstance(parties, bool):
        raise HoahError("parties must be 2 or 3")
    return {"query": " ".join(q.split()), "output": out, "slot": args["slot"], "draw": draw,
            "tier": tier, "exclude": list(ex), "parties": parties}


def card_to_dict(c: Card) -> Dict[str, Any]:
    """A Card back in the YAML card schema (what HOAH sends as `situation`)."""
    def num(x: float):
        return int(x) if float(x).is_integer() else x

    return {
        "id": c.id, "family": c.family, "title": c.title, "tier": c.tier, "world": c.world,
        "stake": num(c.stake),
        "issues": [{"key": i.key, "name": i.name, "options": list(i.options),
                    **({"unit": i.unit} if i.unit else {})} for i in c.issues],
        "sides": {k: {"role": s.role, "reservation": num(s.reservation), "aim": num(s.aim),
                      "points": {ik: [num(v) for v in vs] for ik, vs in s.points.items()},
                      "brief": s.brief, "secret": s.secret, "walk_away": s.walk_away,
                      "clock_cost": s.clock_cost}
                  for k, s in c.sides.items()},
        "clock": {"turns": c.turns},
        "events": [dict(e) for e in c.events],
    }
