"""
Split a task into three parts and decide which character takes which part.

Splitting is one stateless model call that returns JSON: three parts, each with
a category from CATEGORIES and a 0-1 "fit" per character, judged from the
characters' profiles (their front matter and persona summary). Fit is the
planner's prior guess; the measured emowrap effect (effects.py) is the evidence.

Assignment tries all 3! = 6 ways to give the three parts to the three
characters and keeps the one with the highest total of

    fit(character, part) + explore_weight * sampled_effect(character, category)

where sampled_effect is a Thompson sample from the character's posterior for
that category. Early on the samples are wide and the fit dominates; as effects
are measured, the evidence takes over.
"""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# The fixed taxonomy the planner labels parts with; effects are learned per label.
CATEGORIES: Dict[str, str] = {
    "analysis": "break a problem down, find causes, weigh evidence",
    "planning": "sequence steps, allocate resources, set milestones",
    "communication": "explain, persuade or negotiate with people",
    "critique": "find risks, flaws, lies and failure modes",
    "creative": "generate new options, framings or ideas",
    "synthesis": "reconcile competing views into one position",
}
N_PARTS = 3
SPLIT_MAX_TOKENS = 900
_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


class PlanError(RuntimeError):
    """The planner's reply could not be turned into three valid parts."""


@dataclass
class Part:
    title: str
    instructions: str
    category: str
    fit: Dict[str, float] = field(default_factory=dict)
    category_raw: Optional[str] = None   # the planner's own label when it was not in CATEGORIES

    @property
    def category_fallback(self) -> bool:
        return self.category_raw is not None

    def as_dict(self) -> Dict:
        d = {"title": self.title, "instructions": self.instructions,
             "category": self.category, "fit": self.fit}
        if self.category_fallback:
            d.update(category_fallback=True, category_raw=self.category_raw)
        return d


def profile(character) -> str:
    """A short public profile of a character for the planner."""
    s = character.spec
    first_para = s["body"].split("\n\n", 1)[0].replace("\n", " ").strip()
    return (f"- id: {s['id']} (\"{s['display_name']}\")\n"
            f"  disposition: {s['disposition']}; risk: {s['risk_tolerance']}; "
            f"register: {s['emotional_register']}\n"
            f"  opening style: {s['opening_style']}\n"
            f"  summary: {first_para[:400]}")


def split_prompt(task: str, characters: Sequence) -> Tuple[str, str]:
    ids = [c.character_id for c in characters]
    cats = "\n".join(f"- {k}: {v}" for k, v in CATEGORIES.items())
    team = "\n".join(profile(c) for c in characters)
    example = {"parts": [{"title": "...", "instructions": "...", "category": "analysis",
                          "fit": {i: 0.5 for i in ids}} for _ in range(N_PARTS)]}
    system = ("You are a planner. You split a task into parts for a team. "
              "Reply with one JSON object and nothing else.")
    user = (f"Task:\n{task.strip()}\n\n"
            f"Split it into exactly {N_PARTS} parts that can be done separately and together "
            f"cover the task. Give each part a short title, clear instructions (2-4 sentences, "
            f"self-contained: the worker sees only the task and its own part), and one category:\n"
            f"{cats}\n\n"
            f"The team (one part each):\n{team}\n\n"
            f"For every part, rate how well each team member fits it, from 0 to 1, "
            f"using these ids exactly: {', '.join(ids)}.\n\n"
            f"Reply in this JSON shape:\n{json.dumps(example)}")
    return system, user


def parse_parts(raw: str, ids: Sequence[str]) -> List[Part]:
    """Planner reply -> exactly N_PARTS parts. Raises PlanError on anything else."""
    m = _JSON_BLOCK.search(raw or "")
    if not m:
        raise PlanError("planner reply holds no JSON object")
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise PlanError(f"planner reply is not valid JSON: {e}") from e
    items = data.get("parts") if isinstance(data, dict) else None
    if not isinstance(items, list) or len(items) != N_PARTS:
        raise PlanError(f"planner must return exactly {N_PARTS} parts; got "
                        f"{len(items) if isinstance(items, list) else type(items).__name__}")
    parts = []
    for i, it in enumerate(items, 1):
        if not isinstance(it, dict):
            raise PlanError(f"part {i} is not an object")
        title = str(it.get("title") or "").strip()
        instructions = str(it.get("instructions") or "").strip()
        if not title or not instructions:
            raise PlanError(f"part {i} needs a title and instructions")
        category = str(it.get("category") or "").strip().lower()
        category_raw = None
        if category not in CATEGORIES:
            # unknown label: learn it under the default, but mark the row so the
            # skip_fallback switch can keep it out of the "analysis" posterior
            category_raw, category = category[:40], "analysis"
        raw_fit = it.get("fit") if isinstance(it.get("fit"), dict) else {}
        fit = {}
        for cid in ids:
            try:
                fit[cid] = min(1.0, max(0.0, float(raw_fit.get(cid, 0.5))))
            except (TypeError, ValueError):
                fit[cid] = 0.5
        parts.append(Part(title, instructions, category, fit, category_raw))
    return parts


def split_task(chat, task: str, characters: Sequence, retries: int = 1) -> List[Part]:
    """One planner call (plus ``retries`` more on a bad reply) -> three parts."""
    if not task or not task.strip():
        raise PlanError("the task is empty")
    system, user = split_prompt(task, characters)
    ids = [c.character_id for c in characters]
    last: Optional[PlanError] = None
    for attempt in range(retries + 1):
        prompt = user if attempt == 0 else (
            user + f"\n\nYour last reply could not be used ({last}). Reply with the JSON only.")
        raw, _ = chat.complete(system, prompt, temperature=0.2 if attempt else 0.4,
                               max_tokens=SPLIT_MAX_TOKENS)
        try:
            return parse_parts(raw, ids)
        except PlanError as e:
            last = e
    raise PlanError(f"planner failed after {retries + 1} attempt(s): {last}")


def assign(parts: Sequence[Part], ids: Sequence[str],
           sampled_effect: Callable[[str, str], float],
           explore_weight: float = 1.0) -> Tuple[List[str], List[Dict[str, float]]]:
    """Give each part to a different character, maximising fit + weighted sampled effect.

    Returns (character id per part, score breakdown per part). Ties go to the
    first permutation in order, so the result is deterministic for fixed samples.
    """
    if len(parts) != len(ids):
        raise ValueError(f"{len(parts)} parts for {len(ids)} characters")
    samples = {(cid, p.category): sampled_effect(cid, p.category) for p in parts for cid in ids}

    def score(cid: str, p: Part) -> float:
        return p.fit.get(cid, 0.5) + explore_weight * samples[(cid, p.category)]

    best = max(itertools.permutations(ids),
               key=lambda perm: sum(score(cid, p) for cid, p in zip(perm, parts)))
    detail = [{"fit": round(p.fit.get(cid, 0.5), 3),
               "sampled_effect": round(samples[(cid, p.category)], 4),
               "score": round(score(cid, p), 4)} for cid, p in zip(best, parts)]
    return list(best), detail
