"""Reward scoring for completed negotiation scenarios.

Utility (CLAUDE.md §6):
    O_i = (T_i - A_i) / T_i   when lower_is_better
    O_i = (A_i - T_i) / T_i   when higher_is_better

Manipulation-discounted reward:
    R_obj = clip(O_i, -1, 1) * (1 - manipulation_rate)

So MORE manipulation yields LESS reward — the agent is incentivised toward
durable, low-manipulation agreements (EmoMAS's stated goal). A walk-away
(no agreement) earns zero reward.
"""

from typing import Tuple

from .command import Objective, Outcome


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def compute_utility(target: float, achieved: float, direction: str) -> float:
    # Same contract as emomas/dataset/utility.py: never guess a sign.
    if direction not in ("lower_is_better", "higher_is_better"):
        raise ValueError(f"bad utility_direction {direction!r}")
    if target == 0:
        return 0.0
    if direction == "lower_is_better":
        return (target - achieved) / target
    return (achieved - target) / target


def compute_reward(objective: Objective, outcome: Outcome) -> Tuple[float, float]:
    """Return (R_obj, O_i_clipped)."""
    if not outcome.agreement_reached:
        return 0.0, 0.0
    o = compute_utility(objective.target_value, outcome.achieved_value,
                        objective.utility_direction)
    o_clipped = _clip(o, -1.0, 1.0)
    m = _clip(outcome.manipulation_rate, 0.0, 1.0)
    reward = o_clipped * (1.0 - m)       # manipulation discount
    return reward, o_clipped
