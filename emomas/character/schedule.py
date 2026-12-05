"""
Who meets whom, and in which role. The one place to change the schedule.

Default (proposals/character_dialogue/DESIGN.md, "Role mapping"; still an
assumption pending Addi's OK): pairings rotate A-B, B-C, C-A, and within each
round the two characters play the same scenario twice with roles swapped.
"""

from typing import Iterator, List, Sequence, Tuple

PAIRINGS: List[Tuple[str, str]] = [("node_a", "node_b"), ("node_b", "node_c"), ("node_c", "node_a")]
SWAP_ROLES = True          # each round: (x creditor, y debtor) then (y creditor, x debtor)


def matches(pairings: Sequence[Tuple[str, str]] = PAIRINGS, rounds: int = 1,
            swap_roles: bool = SWAP_ROLES) -> Iterator[Tuple[int, str, str]]:
    """Yield (round, creditor_node, debtor_node)."""
    for x, y in pairings:
        for r in range(1, rounds + 1):
            yield r, x, y
            if swap_roles:
                yield r, y, x


def parse_pairs(spec: str) -> List[Tuple[str, str]]:
    """'a-b,b-c' -> [('node_a','node_b'), ('node_b','node_c')]."""
    out = []
    for part in spec.split(","):
        x, y = (p.strip() for p in part.split("-"))
        out.append((x if x.startswith("node_") else f"node_{x}",
                    y if y.startswith("node_") else f"node_{y}"))
    return out
