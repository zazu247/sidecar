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

Which rows enter a posterior, and with what noise, follows the switches in
config.py (all off by default = the PR 2 behaviour). A row measured from
``samples`` sample pairs has noise ``noise_var / samples``. With
``noise: measured`` the per-pair noise is the mean square of the A/A effects
(neutral vs neutral, true effect 0) pooled over all three ledgers, once there
are at least MIN_AA_ROWS of them; until then NOISE_VAR is used.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .config import MeasureConfig

EFFECTS_FILE = "orchestrator_effects.jsonl"
PRIOR_MEAN = 0.0       # before any evidence, an emowrap is assumed to neither help nor hurt
PRIOR_VAR = 0.09       # prior sd 0.3: a 3-point swing on the judge's 0-10 scale is plausible
NOISE_VAR = 0.04       # judge noise per part, sd 0.2 (two-order averaged scores); "fixed" noise mode
MIN_AA_ROWS = 5        # A/A pairs needed before "measured" noise replaces NOISE_VAR
MIN_NOISE_VAR = 0.0025 # floor (sd 0.05) so a lucky run of identical A/A scores cannot freeze the posterior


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
              prior_var: float = PRIOR_VAR, noise_var: float = NOISE_VAR,
              weights: Optional[Iterable[float]] = None) -> Posterior:
    """Normal prior, normal likelihood with known variance -> normal posterior.

    ``weights`` (one per effect, default 1) scale each observation's precision:
    an effect averaged over k sample pairs has variance noise_var / k, weight k.
    """
    xs = [float(x) for x in effects]
    ws = [1.0] * len(xs) if weights is None else [float(w) for w in weights]
    if len(ws) != len(xs):
        raise ValueError("one weight per effect")
    precision = 1.0 / prior_var + sum(ws) / noise_var
    mean = (prior_mean / prior_var + sum(w * x for w, x in zip(ws, xs)) / noise_var) / precision
    return Posterior(mean, 1.0 / precision, len(xs))


def measured_noise_var(rows: Iterable[Dict[str, Any]], default: float = NOISE_VAR) -> Tuple[float, int]:
    """Per-pair noise variance from A/A rows: (mean square of aa_effect, count).

    The true A/A effect is 0, so the mean square (not the sample variance) is
    the right estimate; it also catches a judge that systematically prefers one
    of two neutral answers. Fewer than MIN_AA_ROWS rows: ``default``.
    """
    aa = [float(r["aa_effect"]) for r in rows if r.get("aa_effect") is not None]
    if len(aa) < MIN_AA_ROWS:
        return default, len(aa)
    return max(MIN_NOISE_VAR, sum(x * x for x in aa) / len(aa)), len(aa)


def row_selected(row: Dict[str, Any], category: Optional[str], cfg: Optional[MeasureConfig] = None,
                 with_messages: bool = False) -> bool:
    """Does ``row`` enter the posterior for ``category`` under ``cfg``?"""
    if row.get("effect") is None:
        return False
    if category is not None and row.get("category") != category:
        return False
    cfg = cfg or MeasureConfig()
    if cfg.skip_fallback and row.get("category_fallback"):
        return False
    # rows written before PR 2's review fixes have no count: treated as no messages
    had = bool(row.get("operator_messages") or 0)
    if cfg.operator_rows == "exclude" and had:
        return False
    if cfg.operator_rows == "separate" and had != with_messages:
        return False
    return True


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
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue                   # a half-written last line (a run still appending)
                    self.character.check_owner(row.get("owner"), self.path)
                    rows.append(row)
        return rows

    def add(self, record: Dict[str, Any]) -> None:
        row = {"owner": self.character.owner(), **record}
        with open(self.character.path(EFFECTS_FILE), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def posterior(self, category: Optional[str] = None, cfg: Optional[MeasureConfig] = None,
                  noise_var: float = NOISE_VAR, with_messages: bool = False,
                  rows: Optional[List[Dict[str, Any]]] = None) -> Posterior:
        """Belief about the effect in ``category`` (all categories if None).

        ``cfg`` picks the rows (operator_rows, skip_fallback); ``noise_var`` is
        the per-pair noise; each row is weighted by its sample count.
        """
        rows = self.records() if rows is None else rows
        sel = [r for r in rows if row_selected(r, category, cfg, with_messages)]
        return posterior((r["effect"] for r in sel), noise_var=noise_var,
                         weights=(int(r.get("samples") or 1) for r in sel))

    def summary(self, cfg: Optional[MeasureConfig] = None,
                noise_var: float = NOISE_VAR) -> Dict[str, Dict[str, float]]:
        """Posterior per category seen so far, plus "all"."""
        rows = self.records()
        cats = sorted({r["category"] for r in rows if r.get("effect") is not None})
        out = {c: self.posterior(c, cfg, noise_var, rows=rows).as_dict() for c in cats}
        out["all"] = self.posterior(None, cfg, noise_var, rows=rows).as_dict()
        return out


def diagnostics(ledgers: Iterable[EffectLedger]) -> Dict[str, Any]:
    """How trustworthy the measured effects are, pooled over the given ledgers.

    noise: the A/A estimate (per-pair variance and sd) and its count;
    blindness: how often the judge could tell which answer had the persona
    (0.5 = blind); truncation: share of answers cut off at max_tokens, per arm;
    operator / fallback: rows measured with operator messages or a fallback
    category.
    """
    rows = [r for led in ledgers for r in led.records()]
    nv, n_aa = measured_noise_var(rows)
    blind = [float(r["blind_correct"]) for r in rows if r.get("blind_correct") is not None]

    def trunc(key: str) -> Optional[float]:
        arms = [fr for r in rows for fr in (r.get(key) or [])]
        return round(sum(fr == "length" for fr in arms) / len(arms), 3) if arms else None

    judged = [r for r in rows if r.get("effect") is not None]
    return {
        "rows": len(judged),
        "noise": {"aa_pairs": n_aa, "var": round(nv, 5), "sd": round(math.sqrt(nv), 4),
                  "measured": n_aa >= MIN_AA_ROWS, "fixed_var": NOISE_VAR},
        "blindness": {"checks": len(blind),
                      "persona_guessed": round(sum(blind) / len(blind), 3) if blind else None},
        "truncated": {"with": trunc("finish_with"), "without": trunc("finish_without")},
        "operator_rows": sum(1 for r in judged if r.get("operator_messages")),
        "fallback_rows": sum(1 for r in judged if r.get("category_fallback")),
    }
