"""
Who meets whom, and in which role. The one place to change the schedule.

Default: the one-way CBACBA loop (Addi's standing rule, 2026-12-05).
- Pairs C->B, then B->A, then A->C: the ring walked one way only, never back.
- The lap is run twice (LAPS = 2): 6 matches in all.
- No role swap and no doubling back (SWAP_ROLES = False).
- In each pair the first-named slot OPENS, and the opener always plays the
  CREDITOR (play_match gives turn 1 to the creditor). The second-named slot is
  the debtor. Lap 2 repeats lap 1 exactly, roles included.

Overrides (--pairs, --rounds, --swap on scripts/run_character_match.py, or a
preset) still work, but the defaults follow the rule.
"""

from typing import Iterator, List, Sequence, Tuple

PAIRINGS: List[Tuple[str, str]] = [("node_c", "node_b"), ("node_b", "node_a"), ("node_a", "node_c")]
LAPS = 2                   # how many times the whole one-way lap is walked
SWAP_ROLES = False         # True replays each pair with roles reversed (breaks the one-way rule)
OPENER_ROLE = "creditor"   # the first-named slot of each pair plays this role and speaks first


def matches(pairings: Sequence[Tuple[str, str]] = PAIRINGS, laps: int = LAPS,
            swap_roles: bool = SWAP_ROLES) -> Iterator[Tuple[int, str, str]]:
    """Yield (lap, creditor_node, debtor_node): every pair of a lap, in order,
    then the next lap. The creditor is the opener (first-named)."""
    for lap in range(1, laps + 1):
        for x, y in pairings:
            yield lap, x, y
            if swap_roles:
                yield lap, y, x


def parse_pairs(spec: str) -> List[Tuple[str, str]]:
    """'c-b,b-a' -> [('node_c','node_b'), ('node_b','node_a')]; first-named opens."""
    out = []
    for part in spec.split(","):
        x, y = (p.strip() for p in part.split("-"))
        out.append((x if x.startswith("node_") else f"node_{x}",
                    y if y.startswith("node_") else f"node_{y}"))
    return out
