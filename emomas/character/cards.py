"""
Situation cards: the scenarios that character matches play (v2).

Design: proposals/situation_cards/DESIGN.md. A card is one YAML file in
emomas/data/cards/<family>/<id>.yaml: a concrete world, a PACKAGE of 2 to 5
issues (one option is chosen per issue), and for each side a private points
table, a reservation, a brief, a secret, a walk-away and a clock cost.

Scoring (Addi, 2026-12-06: "use points"). A side scores a package by summing
its own points table (its best package = 100 points). The paper's utility is
unchanged; only what the numbers mean changes:
    A_i = the side's points for the agreed package
    T_i = the side's reservation (the fewest points it can accept)
    O_i = (A_i - T_i) / T_i            (higher_is_better, paper eq. as before)
So a deal at the reservation scores 0, the same as walking away or running out
of turns, and every better deal scores above 0. `aim` is the side's best
realistic outcome inside the deal zone; it is shown to the side, not scored.

    cards = load_all()                         # {card_id: Card}, validated
    queue = slot_queue("node_c", cards)        # the slot's own theme queue
    card = pick_card(queue, draw=0)            # deterministic draw
    ring = slot_queue("node_c", cards, parties=3)   # three-sided cards (ring mode)

Three-sided cards (Addi, 2026-12-07: one three-way negotiation per round). A
card may have a third side, `third`, beside `opener` and `responder`: the same
fields, its own private points table (best = 100) and reservation. The deal
zone is then the packages that give ALL THREE sides at least their
reservation, and the clock must be a multiple of 3 (9, 12 or 15 turns) so each
side speaks equally often in the C -> B -> A rotation (ring_match.py). Two-sided
cards are unchanged; a queue holds one kind at a time (`parties`).

validate_card refuses a card with:
  - no deal zone: no package gives both sides at least their reservation
    (debt_001 had creditor <= 42 days vs debtor >= 129 days: no deal possible)
  - a points table that does not match the issues or whose best package is
    not 100, a reservation or aim out of range
  - a zone that does not fit the card's tier (curriculum), events outside the
    clock, a clock outside 8..14 turns
  - filler text (Faker-style phrases, too-short fields, a world that is not
    3 to 5 sentences)
"""

import glob
import itertools
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CARDS_DIR = os.path.normpath(os.path.join(HERE, "..", "data", "cards"))
QUEUES_FILE = os.path.join(CARDS_DIR, "queues.yaml")

SIDE_KEYS = ("opener", "responder")
RING_SIDE_KEYS = ("opener", "responder", "third")    # three-sided cards, in speaking order
DIRECTION = "higher_is_better"         # points: every side wants more
POINTS_TOTAL = 100
TIERS = (1, 2, 3)
MIN_TURNS, MAX_TURNS = 8, 14
RING_MIN_TURNS, RING_MAX_TURNS = 9, 15          # three-sided: a multiple of 3 in this range
MIN_ISSUES, MAX_ISSUES = 2, 5
# Tier = difficulty (curriculum): the share of all packages that lie in the deal
# zone, and how many scripted world events the card may carry.
TIER_ZONE_SHARE = {1: (0.15, 0.60), 2: (0.07, 0.30), 3: (0.01, 0.12)}
TIER_EVENTS = {1: (0, 0), 2: (0, 1), 3: (1, 2)}
# Phrases that mark generated filler (the Faker text in the old CSV cards).
FILLER = re.compile(
    r"lorem|ipsum|disintermediate|synergi[sz]e|intuitive metrics|e-?markets|"
    r"mindshare|leverage (?:best-of-breed|cross-platform)|seamless(?:ly)? (?:enable|integrate)|"
    r"\b(?:TODO|TBD|FIXME)\b|<[^>]+>|\{\{", re.I)
_SENT = re.compile(r"[^.!?]+[.!?]+(?=\s|$)")
_KEY = re.compile(r"^[a-z][a-z0-9_]*$")


class CardError(ValueError):
    """A card that would give a match nothing real to play."""


@dataclass
class Issue:
    key: str
    name: str
    options: List[str]           # shown and parsed as text; numbers keep their unit
    unit: str = ""

    def label(self, i: int) -> str:
        o = self.options[i]
        if not self.unit:
            return o
        if self.unit == "$":
            try:
                return f"${float(o):,.0f}"
            except ValueError:
                return f"${o}"
        return f"{o}%" if self.unit == "%" else f"{o} {self.unit}"

    def match(self, text: str) -> Optional[int]:
        """Index of the option named by `text` (case, $, %, commas and the unit ignored)."""
        t = _norm(text, self.unit)
        for i, o in enumerate(self.options):
            if t == _norm(o, self.unit):
                return i
        return None


def _norm(s: str, unit: str = "") -> str:
    s = str(s).strip().lower().strip(".")
    if unit:
        s = s.replace(unit.lower(), " ")
    s = re.sub(r"[\s$,%]+", " ", s).strip()
    try:
        return f"{float(s):g}"
    except ValueError:
        return s


@dataclass
class Side:
    key: str                     # opener | responder | third
    role: str                    # e.g. "harbor master"
    reservation: float           # T_i: fewest points it can accept
    aim: float                   # best realistic outcome in the zone (not scored)
    points: Dict[str, List[float]]
    brief: str                   # private: why it matters, fears, what it can give
    secret: str                  # private: one true fact the other side does not know
    walk_away: str               # private: what this side gets if it walks
    clock_cost: str              # private: what each turn without a deal costs it
    direction: str = DIRECTION

    @property
    def target(self) -> float:
        """T_i of the paper's utility (see module docstring)."""
        return self.reservation

    def score(self, package: Dict[str, int]) -> float:
        return float(sum(self.points[k][i] for k, i in package.items()))


@dataclass
class Card:
    id: str
    family: str
    title: str
    tier: int
    world: str
    stake: float                 # size of what is at stake in dollars (fills debt_amount)
    issues: List[Issue]
    sides: Dict[str, Side]
    turns: int
    events: List[Dict[str, Any]] = field(default_factory=list)
    path: str = ""

    @property
    def keys(self) -> tuple:
        """Side keys in speaking order: (opener, responder) or (opener, responder, third)."""
        return RING_SIDE_KEYS if "third" in self.sides else SIDE_KEYS

    @property
    def parties(self) -> int:
        return len(self.sides)

    def other(self, key: str) -> Side:
        """The other side of a two-sided card."""
        if self.parties != 2:
            raise CardError(f"{self.id}: other() needs a two-sided card; use others()")
        return self.sides["responder" if key == "opener" else "opener"]

    def others(self, key: str) -> List[Side]:
        """Every other side, in speaking order."""
        return [self.sides[k] for k in self.keys if k != key]

    def packages(self):
        """Every package, as {issue_key: option_index}."""
        keys = [i.key for i in self.issues]
        for combo in itertools.product(*(range(len(i.options)) for i in self.issues)):
            yield dict(zip(keys, combo))

    def zone(self) -> List[Dict[str, int]]:
        """Packages that give every side at least its reservation."""
        sides = list(self.sides.values())
        return [p for p in self.packages() if all(s.score(p) >= s.reservation for s in sides)]

    def describe(self, package: Optional[Dict[str, int]]) -> str:
        if not package:
            return "no offer"
        return "; ".join(f"{i.key}={i.label(package[i.key])}" for i in self.issues)

    def parse_package(self, text: str) -> Optional[Dict[str, int]]:
        """'main=35%, upfront=yes; gazette=no; hull_contract=yes' -> package, or
        None unless every issue is named exactly once with one of its options."""
        by_key = {i.key: i for i in self.issues}
        got: Dict[str, int] = {}
        for part in re.split(r"[;,]\s*(?=[A-Za-z_]+\s*[=:])", text.strip()):
            m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*[=:]\s*(.+?)\s*$", part)
            if not m:
                return None
            key = m.group(1).lower()
            if key not in by_key or key in got:
                return None
            idx = by_key[key].match(m.group(2))
            if idx is None:
                return None
            got[key] = idx
        return got if set(got) == set(by_key) else None

    def events_at(self, turn: int) -> List[str]:
        return [e["text"] for e in self.events if int(e["turn"]) == turn]


# ------------------------------------------------------------------ loading
def _text(x: Any) -> str:
    return " ".join(str(x).split())


def _side(key: str, d: Dict[str, Any], where: str) -> Side:
    need = ("role", "reservation", "aim", "points", "brief", "secret", "walk_away", "clock_cost")
    miss = [k for k in need if d.get(k) in (None, "")]
    if miss:
        raise CardError(f"{where}: sides.{key} is missing {', '.join(miss)}")
    return Side(key, _text(d["role"]), float(d["reservation"]), float(d["aim"]),
                {str(k): [float(v) for v in vs] for k, vs in (d["points"] or {}).items()},
                _text(d["brief"]), _text(d["secret"]), _text(d["walk_away"]), _text(d["clock_cost"]))


def parse_card(data: Dict[str, Any], path: str = "") -> Card:
    where = os.path.basename(path) or str(data.get("id", "?"))
    for k in ("id", "family", "title", "tier", "world", "stake", "issues", "sides", "clock"):
        if k not in data:
            raise CardError(f"{where}: missing field {k!r}")
    issues = []
    for d in data["issues"] or []:
        if not d.get("key") or not d.get("name") or not d.get("options"):
            raise CardError(f"{where}: every issue needs key, name and options")
        issues.append(Issue(str(d["key"]), _text(d["name"]), [str(o) for o in d["options"]],
                            str(d.get("unit") or "")))
    sides = data["sides"] or {}
    if set(sides) not in (set(SIDE_KEYS), set(RING_SIDE_KEYS)):
        raise CardError(f"{where}: sides must be exactly {SIDE_KEYS} or {RING_SIDE_KEYS}, "
                        f"got {sorted(sides)}")
    keys = RING_SIDE_KEYS if "third" in sides else SIDE_KEYS
    return Card(
        id=str(data["id"]), family=str(data["family"]), title=_text(data["title"]),
        tier=int(data["tier"]), world=_text(data["world"]), stake=float(data["stake"]),
        issues=issues, sides={k: _side(k, sides[k], where) for k in keys},
        turns=int((data["clock"] or {}).get("turns", 0)),
        events=[{"turn": int(e["turn"]), "text": _text(e["text"])} for e in (data.get("events") or [])],
        path=path)


def validate_card(c: Card) -> List[str]:
    """Problems with a card; [] if it is playable. load_card raises on any."""
    p: List[str] = []
    if c.tier not in TIERS:
        p.append(f"tier {c.tier} not in {TIERS}")
    if not MIN_ISSUES <= len(c.issues) <= MAX_ISSUES:
        p.append(f"{len(c.issues)} issues (need {MIN_ISSUES} to {MAX_ISSUES})")
    keys = [i.key for i in c.issues]
    if len(set(keys)) != len(keys):
        p.append("duplicate issue keys")
    for i in c.issues:
        if not _KEY.match(i.key):
            p.append(f"issue key {i.key!r} must be lower_snake_case")
        if len(i.options) < 2:
            p.append(f"issue {i.key}: needs at least 2 options")
        if len({_norm(o, i.unit) for o in i.options}) != len(i.options):
            p.append(f"issue {i.key}: options are not distinct")
    for s in c.sides.values():
        if set(s.points) != set(keys):
            p.append(f"{s.key}.points must cover exactly the issues {keys}, got {sorted(s.points)}")
            continue
        for i in c.issues:
            if len(s.points[i.key]) != len(i.options):
                p.append(f"{s.key}.points.{i.key} has {len(s.points[i.key])} values for "
                         f"{len(i.options)} options")
            if min(s.points[i.key], default=0) < 0:
                p.append(f"{s.key}.points.{i.key} has a negative value")
    if p:
        return p
    for s in c.sides.values():
        best = sum(max(s.points[k]) for k in keys)
        if best != POINTS_TOTAL:
            p.append(f"{s.key}: best package scores {best:g}, must be {POINTS_TOTAL}")
        if not 0 < s.reservation <= s.aim <= POINTS_TOTAL:
            p.append(f"{s.key}: need 0 < reservation ({s.reservation:g}) <= aim ({s.aim:g}) <= {POINTS_TOTAL}")
    # the sides must want different things, or there is nothing to negotiate
    sk = list(c.sides)
    for x, y in itertools.combinations(sk, 2):
        if all(c.sides[x].points[k] == c.sides[y].points[k] for k in keys):
            p.append("both sides have the same points table" if len(sk) == 2
                     else f"{x} and {y} have the same points table")
    zone = c.zone()
    total = 1
    for i in c.issues:
        total *= len(i.options)
    if not zone:
        p.append("no deal zone: no package gives every side its reservation")
    else:
        share = len(zone) / total
        a, b = TIER_ZONE_SHARE.get(c.tier, (0, 1))
        if not a <= share <= b:
            p.append(f"tier {c.tier}: {len(zone)}/{total} packages ({share:.0%}) in the zone, "
                     f"expected {a:.0%}..{b:.0%}")
        for s in c.sides.values():
            top = max(s.score(z) for z in zone)
            if s.aim != top:
                p.append(f"{s.key}: aim {s.aim:g} should be its best score in the zone, {top:g}")
    if c.parties == 3:
        if not (RING_MIN_TURNS <= c.turns <= RING_MAX_TURNS and c.turns % 3 == 0):
            p.append(f"clock.turns {c.turns}: a three-sided card needs a multiple of 3 in "
                     f"{RING_MIN_TURNS}..{RING_MAX_TURNS}")
    elif not MIN_TURNS <= c.turns <= MAX_TURNS:
        p.append(f"clock.turns {c.turns} outside {MIN_TURNS}..{MAX_TURNS}")
    lo_e, hi_e = TIER_EVENTS.get(c.tier, (0, 2))
    if not lo_e <= len(c.events) <= hi_e:
        p.append(f"tier {c.tier}: {len(c.events)} events, expected {lo_e}..{hi_e}")
    for e in c.events:
        if not 2 <= e["turn"] <= c.turns - 1:
            p.append(f"event at turn {e['turn']} is outside 2..{c.turns - 1}")
    # filler and thin text
    n = len(_SENT.findall(c.world.strip() + " "))
    if not 3 <= n <= 5:
        p.append(f"world has {n} sentences (need 3 to 5)")
    texts = {"title": c.title, "world": c.world,
             **{f"issue {i.key}": i.name for i in c.issues},
             **{f"{s.key}.{f}": getattr(s, f) for s in c.sides.values()
                for f in ("role", "brief", "secret", "walk_away", "clock_cost")},
             **{f"event@{e['turn']}": e["text"] for e in c.events}}
    for name, t in texts.items():
        m = FILLER.search(t)
        if m:
            p.append(f"{name}: looks like filler text ({m.group(0)!r})")
    for s in c.sides.values():
        for f, least in (("brief", 20), ("secret", 10), ("walk_away", 6), ("clock_cost", 5)):
            if len(getattr(s, f).split()) < least:
                p.append(f"{s.key}.{f} is under {least} words")
    if len({s.role.lower() for s in c.sides.values()}) != len(c.sides):
        p.append("both sides have the same role name" if len(c.sides) == 2
                 else "two sides have the same role name")
    return p


def load_card(path: str) -> Card:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    c = parse_card(data, path)
    probs = validate_card(c)
    if os.path.basename(os.path.dirname(path)) != c.family:
        probs.append(f"family {c.family!r} but the file is in {os.path.basename(os.path.dirname(path))}/")
    if os.path.splitext(os.path.basename(path))[0] != c.id:
        probs.append(f"id {c.id!r} does not match the file name")
    if probs:
        raise CardError(f"{c.family}/{c.id}: " + "; ".join(probs))
    return c


def card_paths(root: str = CARDS_DIR) -> List[str]:
    return sorted(glob.glob(os.path.join(root, "*", "*.yaml")))


def load_all(root: str = CARDS_DIR) -> Dict[str, Card]:
    cards: Dict[str, Card] = {}
    for path in card_paths(root):
        c = load_card(path)
        if c.id in cards:
            raise CardError(f"duplicate card id {c.id!r}")
        cards[c.id] = c
    return cards


# ------------------------------------------------------------------ queues
def read_queues(path: str = QUEUES_FILE) -> Dict[str, List[str]]:
    """slot -> its families, in order. Each slot draws only from its own queue,
    like the verifier's per-node objective queues."""
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return {k: list(v) for k, v in data.items()}


def slot_queue(slot: str, cards: Dict[str, Card], queues: Optional[Dict[str, List[str]]] = None,
               tier: Optional[int] = None, parties: int = 2) -> List[Card]:
    """The slot's cards in draw order: easier tiers first, and within a tier the
    slot's families in queue order, so consecutive draws see different themes.
    `parties` keeps two-sided (pairwise matches) or three-sided (ring) cards."""
    queues = queues if queues is not None else read_queues()
    fams = queues.get(slot)
    if not fams:
        raise CardError(f"no card queue for slot {slot!r} in queues.yaml")
    rank = {f: i for i, f in enumerate(fams)}
    pool = [c for c in cards.values() if c.family in rank and (tier is None or c.tier == tier)
            and c.parties == parties]
    if not pool:
        raise CardError(f"slot {slot!r} has no {'three' if parties == 3 else 'two'}-sided cards"
                        + (f" at tier {tier}" if tier else ""))
    return sorted(pool, key=lambda c: (c.tier, rank[c.family], c.id))


def pick_card(queue: List[Card], draw: int) -> Card:
    """The draw-th card of a queue (wraps around)."""
    return queue[draw % len(queue)]


# ------------------------------------------------------------------ draw counter
def _draws_file(state_dir: str, slot: str, parties: int) -> str:
    return os.path.join(state_dir, slot, "card_draws.json" if parties == 2 else "ring_draws.json")


def next_draw(state_dir: str, slot: str, parties: int = 2) -> int:
    """How many cards this slot has opened with so far (persisted), so each new
    round draws the next card of its queue instead of replaying one. Three-sided
    (ring) draws are counted apart, in ring_draws.json."""
    import json
    p = _draws_file(state_dir, slot, parties)
    try:
        with open(p, "r", encoding="utf-8") as fh:
            return int(json.load(fh).get("draws", 0))
    except (OSError, ValueError):
        return 0


def record_draw(state_dir: str, slot: str, card_id: str, parties: int = 2) -> None:
    import json
    p = _draws_file(state_dir, slot, parties)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    n = next_draw(state_dir, slot, parties) + 1
    with open(p, "w", encoding="utf-8") as fh:
        json.dump({"slot": slot, "draws": n, "last_card": card_id}, fh)
