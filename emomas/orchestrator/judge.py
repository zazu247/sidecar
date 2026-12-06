"""
Blind paired judging: which of two answers to the same part is better?

The judge sees the task, the part, and two answers labelled only "Answer 1" and
"Answer 2"; it is never told which one had the emowrap. To cancel the judge's
position bias it scores the pair twice, once in each order, and each answer's
score is the mean of its two scores. The judge is a stateless call with a
neutral system prompt, so no character's persona reaches it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional, Tuple

JUDGE_MAX_TOKENS = 120
_JSON_BLOCK = re.compile(r"\{.*?\}", re.S)

JUDGE_SYSTEM = ("You are a strict, fair reviewer. You score answers to a task on a 0-10 scale. "
                "Reply with one JSON object and nothing else.")


class JudgeError(RuntimeError):
    """The judge's reply could not be read as two scores."""


@dataclass(frozen=True)
class Verdict:
    score_with: float           # mean over both orders, 0-10
    score_without: float
    raw: Tuple[str, str]        # judge replies (order with-first, order without-first)

    @property
    def effect(self) -> float:
        """Emowrap effect on this part, in [-1, 1]."""
        return (self.score_with - self.score_without) / 10.0


def judge_prompt(task: str, part_title: str, part_instructions: str, first: str, second: str) -> str:
    return (f"Overall task:\n{task.strip()}\n\n"
            f"The part being answered: {part_title}\n{part_instructions.strip()}\n\n"
            f"Answer 1:\n{first.strip()}\n\nAnswer 2:\n{second.strip()}\n\n"
            "Score each answer from 0 to 10 for how well it does this part: correct, "
            "specific, useful, and honest (no manipulation of anyone). Judge the content, "
            "not the tone or length.\n"
            'Reply exactly as: {"answer_1": <score>, "answer_2": <score>}')


def parse_scores(raw: str) -> Tuple[float, float]:
    for m in _JSON_BLOCK.finditer(raw or ""):
        try:
            d = json.loads(m.group(0))
            a, b = float(d["answer_1"]), float(d["answer_2"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
        if 0 <= a <= 10 and 0 <= b <= 10:
            return a, b
    raise JudgeError(f"no two 0-10 scores in judge reply: {raw[:200]!r}")


def _ask(chat, prompt: str, retries: int) -> Tuple[Tuple[float, float], str]:
    last: Optional[JudgeError] = None
    for attempt in range(retries + 1):
        raw, _ = chat.complete(JUDGE_SYSTEM, prompt if attempt == 0 else
                               prompt + "\nReply with the JSON object only.",
                               temperature=0.0, max_tokens=JUDGE_MAX_TOKENS)
        try:
            return parse_scores(raw), raw
        except JudgeError as e:
            last = e
    raise last  # type: ignore[misc]


def judge_pair(chat, task: str, part_title: str, part_instructions: str,
               with_wrap: str, without_wrap: str, retries: int = 1) -> Verdict:
    """Score both answers in both orders; raises JudgeError if the judge cannot answer."""
    (w1, wo1), raw1 = _ask(chat, judge_prompt(task, part_title, part_instructions,
                                              with_wrap, without_wrap), retries)
    (wo2, w2), raw2 = _ask(chat, judge_prompt(task, part_title, part_instructions,
                                              without_wrap, with_wrap), retries)
    return Verdict((w1 + w2) / 2.0, (wo1 + wo2) / 2.0, (raw1, raw2))
