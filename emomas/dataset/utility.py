"""Canonical utility formula (CLAUDE.md §6). Verify in Python, never trust a
stored sign. Phase 5 asserts this agrees with verifier/scoring.compute_utility.

    O_i = (T_i - A_i) / T_i   when lower_is_better
    O_i = (A_i - T_i) / T_i   when higher_is_better
"""


def compute_utility(target: float, achieved: float, direction: str) -> float:
    if direction not in ("lower_is_better", "higher_is_better"):
        raise ValueError(f"bad utility_direction {direction!r}")
    if target == 0:
        return 0.0
    if direction == "lower_is_better":
        return (target - achieved) / target
    if direction == "higher_is_better":
        return (achieved - target) / target
    raise ValueError(f"bad utility_direction {direction!r}")
