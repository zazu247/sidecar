"""
How much a character's emowrap helps its agent: the learning signal.

For every part of an orchestrated task the same agent (same model, same user
message) answers twice: once wrapped in the character (its persona, notes and
any operator messages) and once with a neutral system prompt. A blind judge
scores both. The emowrap's effect on that part is

    effect = (score_with - score_without) / 10        in [-1, 1]

Effects are kept per character AND per task category, in the character's own
state folder (owner-stamped like every other state file):

    mem_banks/<slot>/<character_id>/orchestrator_effects.jsonl

The orchestrator's belief about a character's effect in a category is a
Gaussian posterior with known noise (conjugate normal-normal update), and it
assigns parts by Thompson sampling from those posteriors, so it keeps trying a
character in a category until the evidence says where it helps.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

EFFECTS_FILE = "orchestrator_effects.jsonl"
PRIOR_MEAN = 0.0       # before any evidence, an emowrap is assumed to neither help nor hurt
PRIOR_VAR = 0.09       # prior sd 0.3: a 3-point swing on the judge's 0-10 scale is plausible
NOISE_VAR = 0.04       # judge noise per part, sd 0.2 (two-order averaged scores)


@dataclass(frozen=True)
class Posterior:
    mean: float
    var: float
    n: int

    @property
    def sd(self) -> float:
        return math.sqrt(self.var)

    def as_dict(self) -> Dict[str, float]:
        return {"mean": round(self.mean, 4), "sd": round(self.sd, 4), "n": self.n}


def posterior(effects: Iterable[float], prior_mean: float = PRIOR_MEAN,
              prior_var: float = PRIOR_VAR, noise_var: float = NOISE_VAR) -> Posterior:
    """Normal prior, normal likelihood with known variance -> normal posterior."""
    xs = [float(x) for x in effects]
    precision = 1.0 / prior_var + len(xs) / noise_var
    mean = (prior_mean / prior_var + sum(xs) / noise_var) / precision
    return Posterior(mean, 1.0 / precision, len(xs))


class EffectLedger:
    """One character's measured emowrap effects (append-only, owner-checked)."""

    def __init__(self, character) -> None:
        self.character = character
        self.path = os.path.join(character.mem_bank, EFFECTS_FILE)

    def records(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return []
        rows = []
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    self.character.check_owner(row.get("owner"), self.path)
                    rows.append(row)
        return rows

    def add(self, record: Dict[str, Any]) -> None:
        row = {"owner": self.character.owner(), **record}
        with open(self.character.path(EFFECTS_FILE), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def posterior(self, category: Optional[str] = None) -> Posterior:
        """Belief about the effect in ``category`` (all categories if None)."""
        return posterior(r["effect"] for r in self.records()
                         if r.get("effect") is not None
                         and (category is None or r.get("category") == category))

    def summary(self) -> Dict[str, Dict[str, float]]:
        """Posterior per category seen so far, plus "all"."""
        rows = self.records()
        cats = sorted({r["category"] for r in rows if r.get("effect") is not None})
        out = {c: self.posterior(c).as_dict() for c in cats}
        out["all"] = self.posterior().as_dict()
        return out
