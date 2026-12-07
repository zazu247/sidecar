"""
Who meets whom, and in which role. The one place to change the schedule.

Default: the one-way CBACBA loop (Addi's standing rule, 2026-12-05), as Addi
restated it on 2026-12-06: "no lap 2. ever. one round is the same 3 people
talking in the same order, forever. one step is 2 of those people talking."
- One ROUND = C->B, then B->A, then A->C: the ring walked one way only, never
  back. One STEP = one of those matches (two characters talking).
- A run plays one round by default (ROUNDS = 1). More rounds (--rounds N) are
  the same three people in the same order again, each on a NEW situation card
  (character/cards.py draws each opener's next card); a round is never
  replayed.
- No role swap and no doubling back (SWAP_ROLES = False).
- In each pair the first-named slot OPENS: it plays the card's opener side (the
  paper's "creditor" slot on the old debt benchmark) and speaks first.

Ring mode (Addi, 2026-12-07; the default, MODE = "ring"). A round is ONE
situation with THREE sides instead of three two-party matches: the speaker
rotates C -> B -> A -> C every turn ("the arrow marked 'no, the other side
takes its turn' swaps from B to C, or C to A, and runs the full pipeline for
each of them; that's the loop that makes it round"). RING = the speaking
order; the first slot opens, plays the card's opener side and draws the
round's three-sided card from its own queue; the second plays `responder`,
the third `third`. More rounds are the same ring on new cards. The deal,
walk and clock rule is in character/ring_match.py.

Pairwise mode (MODE = "pairwise", or --mode pairwise) keeps the old
three-matches-per-round loop below, unchanged.

Overrides (--mode, --ring, --pairs, --rounds, --swap on
scripts/run_character_match.py, or a preset) still work, but the defaults
follow the rule.
"""

from typing import Iterator, List, Sequence, Tuple

MODES = ("ring", "pairwise")
MODE = "ring"              # one three-way negotiation per round (Addi, 2026-12-07)
RING: Tuple[str, str, str] = ("node_c", "node_b", "node_a")   # speaking order; first opens
PAIRINGS: List[Tuple[str, str]] = [("node_c", "node_b"), ("node_b", "node_a"), ("node_a", "node_c")]
ROUNDS = 1                 # rounds per run; each round draws fresh cards
LAPS = ROUNDS              # old name, kept for callers
SWAP_ROLES = False         # True replays each pair with roles reversed (breaks the one-way rule)
OPENER_ROLE = "creditor"   # debt benchmark path: the first-named slot plays this role and speaks first


def matches(pairings: Sequence[Tuple[str, str]] = PAIRINGS, laps: int = ROUNDS,
            swap_roles: bool = SWAP_ROLES) -> Iterator[Tuple[int, str, str]]:
    """Yield (round, opener_node, responder_node): every pair of a round, in
    order, then the next round. The opener is the first-named slot."""
    for rnd in range(1, laps + 1):
        for x, y in pairings:
            yield rnd, x, y
            if swap_roles:
                yield rnd, y, x


def parse_pairs(spec: str) -> List[Tuple[str, str]]:
    """'c-b,b-a' -> [('node_c','node_b'), ('node_b','node_a')]; first-named opens."""
    out = []
    for part in spec.split(","):
        x, y = (p.strip() for p in part.split("-"))
        out.append((x if x.startswith("node_") else f"node_{x}",
                    y if y.startswith("node_") else f"node_{y}"))
    return out


def rings(order: Sequence[str] = RING, rounds: int = ROUNDS) -> Iterator[Tuple[int, Tuple[str, ...]]]:
    """Yield (round, speaking order) once per round: the same ring each time."""
    order = tuple(order)
    for rnd in range(1, rounds + 1):
        yield rnd, order


def ring_turns(order: Sequence[str], turns: int) -> List[str]:
    """Who speaks at turns 1..turns: the ring, round and round (C, B, A, C, ...)."""
    return [order[(t - 1) % len(order)] for t in range(1, turns + 1)]


def parse_ring(spec: str) -> Tuple[str, ...]:
    """'c,b,a' or 'c-b-a' -> ('node_c', 'node_b', 'node_a'): three different
    slots in speaking order; the first opens."""
    parts = [p.strip() for p in spec.replace("-", ",").split(",") if p.strip()]
    out = tuple(p if p.startswith("node_") else f"node_{p}" for p in parts)
    if len(out) != 3 or len(set(out)) != 3:
        raise ValueError(f"a ring names three different slots, e.g. 'c,b,a'; got {spec!r}")
    return out
