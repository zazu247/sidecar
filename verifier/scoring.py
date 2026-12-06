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

# Failure-mode mining (Addi, 2026-12-06; CLAUDE.md §6): a match that ends within
# 10% of a deal but is NOT a harvestable win is a near-miss — a hard negative
# harvested beside the wins so the dataset stops being survivorship-biased.
# "Within 10% of a deal" = the clipped utility is within this band of the target.
# This classification feeds dataset harvesting only; it changes NO scoring math
# (reward is still R_obj = clip(O_i)*(1-m) and a walk-away still earns zero).
NEAR_MISS_BAND = 0.10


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


def is_win(objective: Objective, outcome: Outcome) -> bool:
    """A harvestable win: an agreement that earned positive reward."""
    reward, _ = compute_reward(objective, outcome)
    return outcome.agreement_reached and reward > 0.0


def classify_near_miss(objective: Objective, outcome: Outcome,
                       band: float = NEAR_MISS_BAND) -> bool:
    """True if the outcome is a near-miss: NOT a win, but it ended within `band`
    (default 10%) of a deal — the clipped utility magnitude |O_i| <= band.

    Mutually exclusive with a win by construction (a win needs reward > 0, which
    forces O_i > band is NOT required — a win is excluded by is_win regardless of
    its margin). The |O_i| magnitude test naturally excludes the walk-away
    sentinel A_i = 0 (then |O_i| = 1), so a no-progress walk-away is a plain
    failure, while a walk-away whose closest offer landed within the band — or an
    agreement that fell just short — is mined.

    This is a dataset-harvest classifier only; it does not feed the reward.
    """
    if is_win(objective, outcome):
        return False
    o = compute_utility(objective.target_value, outcome.achieved_value,
                        objective.utility_direction)
    return abs(_clip(o, -1.0, 1.0)) <= band
