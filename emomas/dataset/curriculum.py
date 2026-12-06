"""
Difficulty-tier curriculum for scenario/card selection (CLAUDE.md §6; Addi,
2026-12-06).

Situation cards already carry a `tier` field (emomas/character/cards.py):

    tier 1 = wide zone, no events
    tier 2 = narrower zone plus a secret
    tier 3 = narrow zone, secrets and events

This module does NOT add a second difficulty field. It is a *policy over that
field*: a scheduler that, given how the agent has been doing, picks which tier
to draw next — wide zones first, then narrower zones with secrets and events as
competence grows (and back down if it stalls). The chosen tier is handed to the
card loader's `slot_queue(slot, cards, queues, tier=...)`, which filters the
slot's draw pool to that tier; `pick_card(queue, next_draw(state_dir, slot))`
then draws from it (emomas/character/cards.py; the draw is persisted per slot,
there are no replays/laps).

Why step-driven, not lap-driven (Addi, 2026-12-06): there is no lap 2, ever —
one round is the same three people in the same order, and one step is two of
them talking. So the curriculum advances purely by accumulating per-match
outcomes, never by replaying a lap or starting a new one.

Changes no paper math. It only orders which scenarios are presented; utility,
the manipulation discount, the reward and the Q-learning update are untouched.
A near-miss (failure-mode mining) counts as partial progress here, so the two
features reinforce each other: close matches move the agent toward the next
tier without needing a full win.
"""

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

# Card tiers, easiest first. Mirrors emomas/character/cards.py `tier`; not a
# second field, just the ordered scale this policy walks.
TIERS: Tuple[int, ...] = (1, 2, 3)
MIN_TIER, MAX_TIER = TIERS[0], TIERS[-1]

# How much each outcome counts toward "ready for the next tier". A near-miss is
# partial credit (it closed to within 10% of a deal), a win is full credit, any
# other result is none.
RESULT_CREDIT: Dict[str, float] = {"win": 1.0, "near_miss": 0.5, "fail": 0.0}


def result_from_command(cmd) -> str:
    """Classify a verifier RewardAndScrapeCommand (duck-typed) into
    'win' | 'near_miss' | 'fail' for the curriculum signal. A win and a
    near-miss are mutually exclusive on the command."""
    if getattr(cmd, "harvest", False):
        return "win"
    if getattr(cmd, "near_miss", False):
        return "near_miss"
    return "fail"


class CurriculumScheduler:
    """Walks the card tiers up (and down) from a rolling window of recent match
    outcomes at the current tier.

    - Promote to the next tier when the last `window` outcomes average at or
      above `promote_threshold` credit and a harder tier exists.
    - Demote to the previous tier when they average at or below
      `demote_threshold` and an easier tier exists.
    The two thresholds leave a dead band between them (hysteresis), and the
    window is cleared on every tier change, so the agent is re-assessed fresh at
    the new tier rather than thrashing on the boundary.

    Deterministic and JSON-serialisable, so a pod can persist it in its own
    mem_bank state and resume.
    """

    def __init__(self, tier: int = MIN_TIER, window: int = 8,
                 promote_threshold: float = 0.75, demote_threshold: float = 0.25,
                 history: Optional[List[str]] = None):
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}, got {tier!r}")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if not 0.0 <= demote_threshold < promote_threshold <= 1.0:
            raise ValueError("need 0 <= demote_threshold < promote_threshold <= 1")
        self._tier = tier
        self.window = window
        self.promote_threshold = promote_threshold
        self.demote_threshold = demote_threshold
        self._recent: Deque[str] = deque((history or [])[-window:], maxlen=window)

    @property
    def tier(self) -> int:
        return self._tier

    def select_tier(self) -> int:
        """The tier to request from the card loader for the next match."""
        return self._tier

    def mean_credit(self) -> float:
        if not self._recent:
            return 0.0
        return sum(RESULT_CREDIT.get(r, 0.0) for r in self._recent) / len(self._recent)

    def record(self, result: str) -> int:
        """Record one match outcome ('win'|'near_miss'|'fail', or a command via
        result_from_command) and return the (possibly changed) current tier.

        A tier only moves on a full window, so a promotion needs a sustained run
        at the current tier, not one lucky match."""
        if result not in RESULT_CREDIT:
            raise ValueError(f"result must be one of {sorted(RESULT_CREDIT)}, got {result!r}")
        self._recent.append(result)
        if len(self._recent) < self.window:
            return self._tier
        avg = self.mean_credit()
        if avg >= self.promote_threshold and self._tier < MAX_TIER:
            self._tier += 1
            self._recent.clear()
        elif avg <= self.demote_threshold and self._tier > MIN_TIER:
            self._tier -= 1
            self._recent.clear()
        return self._tier

    def record_command(self, cmd) -> int:
        """Convenience: record straight from a RewardAndScrapeCommand."""
        return self.record(result_from_command(cmd))

    def to_dict(self) -> Dict:
        return {
            "tier": self._tier,
            "window": self.window,
            "promote_threshold": self.promote_threshold,
            "demote_threshold": self.demote_threshold,
            "recent": list(self._recent),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "CurriculumScheduler":
        return cls(tier=d.get("tier", MIN_TIER), window=d.get("window", 8),
                   promote_threshold=d.get("promote_threshold", 0.75),
                   demote_threshold=d.get("demote_threshold", 0.25),
                   history=d.get("recent"))

    def __repr__(self) -> str:
        return (f"CurriculumScheduler(tier={self._tier}, "
                f"mean_credit={self.mean_credit():.2f}, n={len(self._recent)}/{self.window})")
