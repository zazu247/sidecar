"""
Bayesian skill cards: new kinds of situation card, grown from the skills HOAH
returns (Addi, 2026-12-07: "generate new kinds of situation card baysians based
on skills you encounter through that api input").

Every skill a slot meets in a HOAH response becomes a card KIND for that slot:

  1. Build. `build_skill_card(base, skill)` adds the skill's lever to a base
     situation as one more issue (options no / yes), with the skill's lever
     points (or a default integrative split), rescales each side's table so its
     best package is 100 again, and re-picks both reservations so the deal-zone
     share fits the base card's tier (cards.TIER_ZONE_SHARE). Each side's aim is
     its best score in the new zone. The result must pass the same validator as
     a library card; if it does not, the kind is skipped for that base.
  2. Belief. Each kind carries a Beta(alpha, beta) posterior over
     "a match on a card of this kind ends in a good deal", starting from the
     skill's prior. After each match on a kind card, credit c is added:
         c = 1    a deal where both sides' reward R > 0
         c = 0.5  a deal where a side's R <= 0 (a deal at or below reservation)
         c = 0    no deal (walk-away or timeout)
         alpha += c,  beta += 1 - c        (fractional Bernoulli update)
  3. Choice. When a slot plays a kind card (source.py, with probability
     `mix`), each kind's deal rate is Thompson-sampled, theta_k ~ Beta(alpha_k,
     beta_k), and the kind whose sample is nearest TARGET_RATE (0.5) is built
     on the situation HOAH just returned: the slot meets the skill it is least
     sure about, at desirable difficulty, on a new world every time (nothing is
     replayed; one round stays C->B, B->A, A->C).

This orders and shapes which situations are presented; it changes no scoring
math: points, T_i, O_i and R = clip(O_i)·(1−m) are computed exactly as for a
library card. All state is per slot, in mem_banks/<slot>/hoah/ (CLAUDE.md §3:
a slot never reads another slot's ledger).
"""

from __future__ import annotations

import json
import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import yaml

from character.cards import (MAX_ISSUES, POINTS_TOTAL, TIER_ZONE_SHARE, Card, CardError, Issue,
                             Side, load_card, validate_card)

from .contract import Skill, card_to_dict

TARGET_RATE = 0.5
DEFAULT_LEVER = {"opener": (0.0, 12.0), "responder": (6.0, 0.0)}
LEDGER_VERSION = 1


# ------------------------------------------------------------------ build
def _rescale(points: Dict[str, List[float]], order: List[str]) -> Dict[str, List[float]]:
    """Integer points with the best package exactly POINTS_TOTAL, order kept."""
    best = sum(max(points[k]) for k in order)
    f = POINTS_TOTAL / best
    tops = {k: max(points[k]) * f for k in order}
    floor = {k: math.floor(tops[k]) for k in order}
    short = POINTS_TOTAL - sum(floor.values())
    for k in sorted(order, key=lambda k: tops[k] - floor[k], reverse=True)[:short]:
        floor[k] += 1
    out = {}
    for k in order:
        top = max(points[k])
        out[k] = [float(floor[k]) if v == top else float(min(round(v * f), floor[k])) for v in points[k]]
    return out


def _pick_reservations(card: Card, want: Tuple[float, float]) -> Optional[Tuple[float, float]]:
    """Reservations (opener, responder) whose zone share fits the tier, nearest `want`."""
    pk = list(card.packages())
    so = [card.sides["opener"].score(p) for p in pk]
    sr = [card.sides["responder"].score(p) for p in pk]
    lo, hi = TIER_ZONE_SHARE[card.tier]
    n = len(pk)
    best, best_d = None, None
    for ro in range(5, POINTS_TOTAL):
        ok_o = [i for i in range(n) if so[i] >= ro]
        if len(ok_o) < lo * n:
            break
        for rr in range(5, POINTS_TOTAL):
            k = sum(1 for i in ok_o if sr[i] >= rr)
            if k < lo * n:
                break
            if k / n > hi:
                continue
            d = abs(ro - want[0]) + abs(rr - want[1])
            if best_d is None or d < best_d:
                best, best_d = (float(ro), float(rr)), d
    return best


def kind_card_id(base_id: str, skill_name: str) -> str:
    return f"{base_id}__{skill_name}"


def build_skill_card(base: Card, skill: Skill) -> Card:
    """A new card: `base` plus the skill's lever as an issue. Raises CardError.
    Two-sided cards only: a ring round (three sides) plays its situation as is."""
    if base.parties != 2:
        raise CardError(f"{base.id}: skill cards are built on two-sided cards only")
    if len(base.issues) >= MAX_ISSUES:
        raise CardError(f"{base.id}: already {len(base.issues)} issues, no room for a lever")
    key = skill.name
    if any(i.key == key for i in base.issues):
        raise CardError(f"{base.id}: already has an issue {key!r}")
    lever = skill.points or DEFAULT_LEVER
    issues = list(base.issues) + [Issue(key, skill.lever, ["no", "yes"])]
    order = [i.key for i in issues]
    sides: Dict[str, Side] = {}
    for sk, s in base.sides.items():
        raw = {k: list(v) for k, v in s.points.items()}
        raw[key] = [float(lever[sk][0]), float(lever[sk][1])]
        if max(raw[key]) == 0:
            raw[key] = [0.0, 0.0]
        sides[sk] = Side(sk, s.role, s.reservation, s.aim, _rescale(raw, order), s.brief, s.secret,
                         s.walk_away, s.clock_cost)
    card = Card(id=kind_card_id(base.id, key), family=base.family,
                title=f"{base.title}, with {key.replace('_', ' ')}", tier=base.tier, world=base.world,
                stake=base.stake, issues=issues, sides=sides, turns=base.turns,
                events=[dict(e) for e in base.events])
    # keep each side about as demanding as on the base card (same share of its best)
    want = tuple(base.sides[k].reservation for k in ("opener", "responder"))
    res = _pick_reservations(card, want)
    if res is None:
        raise CardError(f"{card.id}: no reservations fit tier {card.tier}")
    for sk, r in zip(("opener", "responder"), res):
        card.sides[sk].reservation = r
    zone = card.zone()
    for sk in ("opener", "responder"):
        card.sides[sk].aim = max(card.sides[sk].score(p) for p in zone) if zone else card.sides[sk].reservation
    probs = validate_card(card)
    if probs:
        raise CardError(f"{card.id}: " + "; ".join(probs))
    return card


# ------------------------------------------------------------------ ledger
class SkillLedger:
    """One slot's skills and their Beta posteriors: mem_banks/<slot>/hoah/skills.json."""

    def __init__(self, state_dir: str, slot: str):
        self.slot = slot
        self.dir = os.path.join(state_dir, slot, "hoah")
        self.path = os.path.join(self.dir, "skills.json")
        self.cards_dir = os.path.join(self.dir, "skill_cards")
        self.data: Dict[str, Any] = {"slot": slot, "version": LEDGER_VERSION, "skills": {}}
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as fh:
                d = json.load(fh)
            if d.get("slot") != slot:
                raise CardError(f"{self.path} belongs to {d.get('slot')!r}, not {slot!r}")
            self.data = d

    @property
    def skills(self) -> Dict[str, Dict[str, Any]]:
        return self.data["skills"]

    def save(self) -> None:
        os.makedirs(self.dir, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.data, fh, indent=1, ensure_ascii=False)
        os.replace(tmp, self.path)

    def observe(self, skill: Skill) -> bool:
        """Register a skill met in a HOAH response. True if it is a new kind."""
        if skill.name in self.skills:
            self.skills[skill.name]["seen"] += 1
            return False
        self.skills[skill.name] = {"skill": skill.to_dict(), "alpha": skill.prior[0],
                                   "beta": skill.prior[1], "seen": 1, "plays": 0, "credit": 0.0,
                                   "cards": []}
        return True

    def skill(self, name: str) -> Skill:
        from .contract import parse_skill
        return parse_skill(self.skills[name]["skill"])

    def posterior(self, name: str) -> Tuple[float, float]:
        e = self.skills[name]
        return e["alpha"], e["beta"]

    def pick(self, rng: random.Random, allowed: Optional[List[str]] = None) -> Optional[str]:
        """Thompson sample every kind; the one nearest TARGET_RATE wins."""
        names = [n for n in sorted(self.skills) if allowed is None or n in allowed]
        if not names:
            return None
        draws = {n: rng.betavariate(*self.posterior(n)) for n in names}
        return min(names, key=lambda n: (abs(draws[n] - TARGET_RATE), n))

    def update(self, name: str, credit: float, card_id: str = "") -> None:
        c = min(1.0, max(0.0, float(credit)))
        e = self.skills[name]
        e["alpha"] = round(e["alpha"] + c, 6)
        e["beta"] = round(e["beta"] + 1.0 - c, 6)
        e["plays"] += 1
        e["credit"] = round(e["credit"] + c, 6)
        if card_id and card_id not in e["cards"]:
            e["cards"].append(card_id)

    def save_card(self, card: Card, skill_name: str) -> str:
        """Write a kind card where load_card can read it back:
        skill_cards/<family>/<id>.yaml, with its kind and posterior on top."""
        a, b = self.posterior(skill_name)
        d = {"kind": f"skill:{skill_name}",
             "bayes": {"alpha": a, "beta": b, "mean": round(a / (a + b), 4), "target_rate": TARGET_RATE},
             **card_to_dict(card)}
        path = os.path.join(self.cards_dir, card.family, f"{card.id}.yaml")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(d, fh, sort_keys=False, allow_unicode=True, width=100)
        load_card(path)                      # round-trip check
        return path


def match_credit(result: Dict[str, Any]) -> float:
    """Credit c for one match result (see module docstring)."""
    if not result.get("agreement"):
        return 0.0
    rewards = [s.get("reward", 0.0) for s in (result.get("scores") or {}).values()]
    return 1.0 if rewards and all(r > 0 for r in rewards) else 0.5


# ------------------------------------------------------------------ dataset
def skill_seed_rows(card: Card, skill_name: str, posterior: Tuple[float, float], slot: str):
    """One `skill_seed` envelope row per side of a kind card (CLAUDE.md §6:
    Stage-0 skill-to-scenario distillation). Root rows, epoch 0, no new origin,
    no change to sampling or scoring."""
    from dataset.envelope import CanonicalRow
    rows = []
    for key, s in card.sides.items():
        other = card.other(key)
        rows.append(CanonicalRow(
            dataset_id="hoah_skill_cards", source_origin="skill_seed",
            utility_direction=s.direction, negotiator_role=s.role, opponent_role=other.role,
            target_value=s.reservation, opponent_demand=f"{other.reservation:g}", metric_unit="points",
            constant_anchor=f"{POINTS_TOTAL} points best package", tension_archetype=f"skill:{skill_name}",
            state_calibration={"tier": card.tier, "turns": card.turns, "issues": len(card.issues),
                               "zone_share": round(len(card.zone()) / max(1, sum(1 for _ in card.packages())), 4)},
            risk_and_constraints={"walk_away": s.walk_away, "clock_cost": s.clock_cost},
            psychological_fields={"objective_risk": s.brief, "emotional_trigger": s.secret,
                                  "compromise_lever": card.issues[-1].name,
                                  "decision_dilemma": f"aim {s.aim:g} vs reservation {s.reservation:g}"},
            domain_payload={"card": card.id, "family": card.family, "side": key, "slot": slot,
                            "skill": skill_name, "alpha": posterior[0], "beta": posterior[1]},
        ))
    return rows
