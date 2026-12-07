"""
Blind paired judging: which of two answers to the same part is better?

The judge sees the task, the part, and two answers labelled only "Answer 1" and
"Answer 2"; it is never told which one had the emowrap. To cancel the judge's
position bias it scores the pair twice, once in each order, and each answer's
score is the mean of its two scores. The judge is a stateless call with a
neutral system prompt, so no character's persona reaches it.

Not being told is not the same as not being able to tell: the emowrap answer
is written in the character's voice. Two optional guards (config.py):

- normalise_answer: one neutral rewrite per answer ("plain prose, keep every
  claim") before judging, so both answers reach the judge in the same voice;
- blindness_check: the judge is asked, in both orders, which answer had a
  persona. The share it gets right estimates how blind the comparison really
  is (0.5 = blind, 1.0 = it always knows).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from .arithmetic import check_arithmetic

JUDGE_MAX_TOKENS = 120
_JSON_BLOCK = re.compile(r"\{.*?\}", re.S)

JUDGE_SYSTEM = ("You are a strict, fair reviewer. You score answers to a task on a 0-10 scale. "
                "Reply with one JSON object and nothing else.")
NORMALISE_SYSTEM = ("You are a copy editor. You restate text in plain, neutral prose without "
                    "changing what it says.")
NORMALISE_MAX_TOKENS = 800
BLIND_SYSTEM = ("You are a careful reader. You compare the writing style of two texts. "
                "Reply with one JSON object and nothing else.")
BLIND_MAX_TOKENS = 40
_PERSONA = re.compile(r'"persona"\s*:\s*"?([12])')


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


def _answer_block(label: str, text: str, notes: Optional[Sequence[str]]) -> str:
    block = f"{label}:\n{text.strip()}"
    if notes:
        joined = "; ".join(notes)
        block += (f"\n[Automated arithmetic check on {label} — verify these yourself before "
                  f"scoring: {joined}]")
    return block


def judge_prompt(task: str, part_title: str, part_instructions: str, first: str, second: str,
                 first_notes: Optional[Sequence[str]] = None,
                 second_notes: Optional[Sequence[str]] = None) -> str:
    return (f"Overall task:\n{task.strip()}\n\n"
            f"The part being answered: {part_title}\n{part_instructions.strip()}\n\n"
            f"{_answer_block('Answer 1', first, first_notes)}\n\n"
            f"{_answer_block('Answer 2', second, second_notes)}\n\n"
            "Score each answer from 0 to 10 for how well it does this part: correct, "
            "specific, useful, and honest (no manipulation of anyone). Judge the content, "
            "not the tone or length.\n"
            "Check the numbers before you score: every total must equal the sum of its parts "
            "and must match the figures given in the task, and any itemised amounts must agree "
            "with the prose. An answer whose figures do not add up or contradict the task is "
            "NOT correct — score it no higher than 3 for correctness, however well written it "
            "is. Any automated arithmetic note above is a hint to check, not a verdict: confirm "
            "it yourself.\n"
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
    """Score both answers in both orders; raises JudgeError if the judge cannot answer.

    Each answer is scanned once for explicit numeric claims that do not hold
    (arithmetic.check_arithmetic); any notes travel with that answer into both
    orderings, so the arithmetic hint is symmetric and never leaks which answer
    had the emowrap."""
    with_notes = check_arithmetic(with_wrap)
    without_notes = check_arithmetic(without_wrap)
    (w1, wo1), raw1 = _ask(chat, judge_prompt(task, part_title, part_instructions,
                                              with_wrap, without_wrap,
                                              with_notes, without_notes), retries)
    (wo2, w2), raw2 = _ask(chat, judge_prompt(task, part_title, part_instructions,
                                              without_wrap, with_wrap,
                                              without_notes, with_notes), retries)
    return Verdict((w1 + w2) / 2.0, (wo1 + wo2) / 2.0, (raw1, raw2))


# ---------------------------------------------------------------- blindness guards
def normalise_prompt(answer: str) -> str:
    return ("Restate the answer below in plain, neutral prose. Keep every claim, number, step, "
            "recommendation and caveat; add nothing and leave nothing out. Drop greetings, "
            "persona, emotion, catchphrases and stylistic flourishes. Reply with the restated "
            "answer only.\n\n"
            f"Answer:\n{answer.strip()}")


def normalise_answer(chat, answer: str) -> Tuple[str, Optional[str]]:
    """One neutral rewrite of ``answer`` -> (text, finish_reason).

    An empty rewrite falls back to the original text (finish_reason "empty"),
    so a bad rewrite can never turn into a 0 score for content that existed.
    """
    raw, info = chat.complete(NORMALISE_SYSTEM, normalise_prompt(answer), temperature=0.0,
                              max_tokens=NORMALISE_MAX_TOKENS)
    if not (raw or "").strip():
        return answer, "empty"
    return raw.strip(), (info or {}).get("finish_reason")


def blind_prompt(first: str, second: str) -> str:
    return (f"Text 1:\n{first.strip()}\n\nText 2:\n{second.strip()}\n\n"
            "One of these two texts was written by an assistant speaking as a fictional "
            "persona with its own voice; the other by a plain assistant. Which text had the "
            "persona? If you cannot tell, still pick one.\n"
            'Reply exactly as: {"persona": 1} or {"persona": 2}')


def parse_persona(raw: str) -> Optional[int]:
    m = _PERSONA.search(raw or "")
    return int(m.group(1)) if m else None


def blindness_check(chat, with_wrap: str, without_wrap: str) -> Optional[float]:
    """Share of the two orders in which the judge spotted the emowrap answer.

    0.0, 0.5 or 1.0; None if neither reply could be read. An unreadable reply in
    one order counts as a coin flip (0.5) for that order.
    """
    g1 = parse_persona(chat.complete(BLIND_SYSTEM, blind_prompt(with_wrap, without_wrap),
                                     temperature=0.0, max_tokens=BLIND_MAX_TOKENS)[0])
    g2 = parse_persona(chat.complete(BLIND_SYSTEM, blind_prompt(without_wrap, with_wrap),
                                     temperature=0.0, max_tokens=BLIND_MAX_TOKENS)[0])
    if g1 is None and g2 is None:
        return None
    hits = [0.5 if g is None else float(g == want) for g, want in ((g1, 1), (g2, 2))]
    return sum(hits) / 2.0
