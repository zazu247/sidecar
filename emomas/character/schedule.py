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

Overrides (--pairs, --rounds, --swap on scripts/run_character_match.py, or a
preset) still work, but the defaults follow the rule.
"""

from typing import Iterator, List, Sequence, Tuple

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
