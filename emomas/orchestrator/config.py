"""
Measurement switches for the task orchestrator (PR 2 review, points 1-5).

Every switch defaults to the PR 2 behaviour, so a run without an
``orchestrator:`` preset section measures and learns exactly as before. What
is always on, because it changes no maths, is extra bookkeeping in each ledger
row: operator message and note counts, finish_reason per arm, whether the
planner's category was a fallback, and a UTC timestamp.

  normalise         Before judging, each answer is restated by one neutral
                    rewrite call ("plain prose, keep every claim"), so the judge
                    compares content rather than the character's voice.
  blind_check       After judging, the judge is asked (both orders) which answer
                    had a persona. The share it gets right is logged per row; a
                    share well above 0.5 means the comparison is not blind.
  aa_pairs          Per part, one more neutral answer is drawn and judged against
                    the first neutral answer (an A/A pair). Its "effect" is pure
                    noise: generation luck plus judge noise.
  samples           Answers per arm (with and without the emowrap). Each sample
                    pair is judged; the part's effect is their mean.
  noise             "fixed": the posterior uses effects.NOISE_VAR.
                    "measured": it uses the variance of the A/A effects pooled
                    over all three ledgers (once there are enough of them),
                    divided by each row's sample count.
  operator_rows     Rows measured while the character had operator messages:
                    "include" (as before), "exclude" from the posterior, or
                    "separate" (a posterior of their own, used when the character
                    has messages in the current cycle).
  skip_fallback     Leave rows whose planner category was unknown (and fell back
                    to "analysis") out of the posterior.

Turn them on in a preset (experiments/presets/orchestrator_measured.yaml) or
with --set orchestrator.<name>=<value>.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Dict, Optional

NOISE_MODES = ("fixed", "measured")
OPERATOR_ROW_MODES = ("include", "exclude", "separate")


class ConfigError(ValueError):
    """An orchestrator switch has a bad value."""


@dataclass(frozen=True)
class MeasureConfig:
    normalise: bool = False
    blind_check: bool = False
    aa_pairs: bool = False
    samples: int = 1
    noise: str = "fixed"
    operator_rows: str = "include"
    skip_fallback: bool = False

    def __post_init__(self) -> None:
        for name in ("normalise", "blind_check", "aa_pairs", "skip_fallback"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"orchestrator.{name} must be true or false; got {getattr(self, name)!r}")
        if not isinstance(self.samples, int) or isinstance(self.samples, bool) or not 1 <= self.samples <= 8:
            raise ConfigError(f"orchestrator.samples must be an integer 1-8; got {self.samples!r}")
        if self.noise not in NOISE_MODES:
            raise ConfigError(f"orchestrator.noise must be one of {NOISE_MODES}; got {self.noise!r}")
        if self.operator_rows not in OPERATOR_ROW_MODES:
            raise ConfigError(f"orchestrator.operator_rows must be one of {OPERATOR_ROW_MODES}; "
                              f"got {self.operator_rows!r}")

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "MeasureConfig":
        d = d or {}
        if not isinstance(d, dict):
            raise ConfigError("the orchestrator section must be a mapping")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ConfigError(f"unknown orchestrator switch(es): {', '.join(unknown)}")
        return cls(**d)

    def as_dict(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}
