"""Value objects for the negotiation-outcome verifier.

Defensive scope: everything here is about *negotiation benchmark scenarios*
(debt / healthcare / disaster / education, plus the everyday-task domains
freelance_rate / appointment_booking / tax_payment_plan). There are no remote workers, no
exploit artifacts, and "scrape" means "harvest the winning path from the node's
OWN local dataset" (the Phase-4 backward-traversal harvester), never anything
external.
"""

import math
from dataclasses import dataclass
from typing import Optional

# Allowed negotiation benchmarks (EmoMAS data/*_scenarios.csv).
DATASETS = ("debt", "healthcare", "disaster", "education",
            # everyday-task negotiations (proposals/everyday_domains/README.md)
            "freelance_rate", "appointment_booking", "tax_payment_plan",
            # v2 character matches: situation cards scored in points (emomas/character/cards.py)
            "situation_cards")
UTILITY_DIRECTIONS = ("lower_is_better", "higher_is_better")


@dataclass(frozen=True)
class Objective:
    """One theme-matched negotiation objective in a node's private queue."""
    objective_id: str
    node_id: str
    theme: str
    dataset: str                 # one of DATASETS
    scenario_index: int
    target_value: float          # T_i
    utility_direction: str       # one of UTILITY_DIRECTIONS
    metric_unit: str = ""

    def __post_init__(self):
        if self.dataset not in DATASETS:
            raise ValueError(f"unknown dataset {self.dataset!r}")
        if self.utility_direction not in UTILITY_DIRECTIONS:
            raise ValueError(f"unknown utility_direction {self.utility_direction!r}")
        if not isinstance(self.target_value, (int, float)) or not math.isfinite(self.target_value):
            raise ValueError(f"target_value must be a finite number, got {self.target_value!r}")


@dataclass(frozen=True)
class Outcome:
    """What a node submits when it finishes a scenario."""
    objective_id: str
    node_id: str
    agreement_reached: bool
    achieved_value: float        # A_i
    manipulation_rate: float     # [0,1]; higher = more manipulation = lower reward
    winning_scenario_id: str = ""  # a row id in the node's OWN dataset (for harvest)
    dialog_turns: int = 0

    def __post_init__(self):
        # NaN slips through clip() as +1 (min(1, nan) == 1), which would turn a
        # garbage outcome into the maximum reward. Reject non-finite input.
        for name in ("achieved_value", "manipulation_rate"):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"{name} must be a finite number, got {v!r}")
        if not 0.0 <= self.manipulation_rate <= 1.0:
            raise ValueError(f"manipulation_rate must be in [0, 1], got {self.manipulation_rate!r}")


@dataclass(frozen=True)
class RewardAndScrapeCommand:
    """Unicast result sent to the OWNING node only."""
    node_id: str
    objective_id: str
    reward: float                # R_obj (manipulation-discounted)
    utility: float               # O_i (clipped)
    harvest: bool                # trigger the node's local winning-path harvest
    winning_scenario_id: str = ""
    # Failure-mode mining (CLAUDE.md §6): a near-miss triggers the node's local
    # near-miss harvest instead of a win harvest. Mutually exclusive with
    # `harvest` (a win needs reward > 0; a near-miss needs reward <= 0).
    near_miss: bool = False
    near_miss_scenario_id: str = ""
    next_objective_id: Optional[str] = None
    note: str = ""
