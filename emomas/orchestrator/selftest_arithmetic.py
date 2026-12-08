"""
Self-test for the judge's arithmetic / numeric-consistency check
(orchestrator/arithmetic.py and its wiring into orchestrator/judge.py).

Run from emomas/:  python orchestrator/selftest_arithmetic.py

No LLM, GPU, server or database. A tiny scripted chat stands in for the judge so
we can assert that a numeric note reaches it and that the paired call still
returns a verdict. Covers:
  - check_arithmetic flags an explicit equation that is wrong, a list that does
    not match its stated total, and a wrong product; and stays silent on correct
    figures, on "or" alternatives, and on prose with no explicit numeric claim
  - the specific regression: a repayment plan whose parts total $11,000 but are
    stated as $12,000 is flagged
  - judge_prompt embeds the arithmetic instruction and any per-answer note
  - judge_pair carries each answer's note into both orderings (symmetric) and
    still returns two scores
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # emomas/

from orchestrator.arithmetic import check_arithmetic  # noqa: E402
from orchestrator import judge as J  # noqa: E402

FAILURES = []


def check(name, cond):
    print(f"  {'OK' if cond else 'XX'} {name}")
    if not cond:
        FAILURES.append(name)


def test_checker_flags():
    print("check_arithmetic flags bad figures")
    n = check_arithmetic("We pay $3,000 + $3,000 + $5,000 = $12,000 over the quarter.")
    check("wrong equation flagged", len(n) == 1 and "11,000" in n[0])

    n = check_arithmetic("Three instalments of $3,000, $3,000 and $5,000, for a total of $12,000.")
    check("list-vs-total mismatch flagged", len(n) == 1 and "11,000" in n[0])

    n = check_arithmetic("At 4 x $3,000 = $11,000 the schedule clears.")
    check("wrong product flagged", len(n) == 1 and "12,000" in n[0])


def test_checker_silent():
    print("check_arithmetic stays quiet when it should")
    check("correct equation -> no note",
          check_arithmetic("$3,000 + $3,000 + $6,000 = $12,000 total.") == [])
    check("correct list/total -> no note",
          check_arithmetic("Pay $4,000, $4,000 and $4,000, for a total of $12,000.") == [])
    check("'or' alternatives not summed",
          check_arithmetic("Choose $3,000 or $5,000 or $12,000, for a total of $12,000.") == [])
    check("plain prose -> no note",
          check_arithmetic("We will agree a fair repayment plan and review monthly.") == [])
    check("empty -> no note", check_arithmetic("") == [])


def test_regression_1100_vs_1200():
    print("regression: $11k parts stated as $12k")
    plan = ("Initial payment of $3,000 within 7 days, a second payment of $3,000 at day 30, "
            "and a final payment of $5,000 at day 60, for a total of $12,000 owed.")
    notes = check_arithmetic(plan)
    check("plan flagged", bool(notes))
    check("note names the real sum 11,000", any("11,000" in x for x in notes))


def test_prompt_embeds():
    print("judge_prompt embeds rubric + notes")
    p = J.judge_prompt("task", "Part", "do it", "ans one", "ans two",
                       first_notes=["foo does not add up"], second_notes=None)
    check("arithmetic instruction present", "every total must equal the sum of its parts" in p)
    check("note rendered on answer 1", "Automated arithmetic check on Answer 1" in p
          and "foo does not add up" in p)
    check("no note block on answer 2", "Automated arithmetic check on Answer 2" not in p)


class _ScriptedChat:
    """Minimal stand-in for StatelessChat.complete used by the judge."""
    def __init__(self):
        self.prompts = []

    def complete(self, system, user, temperature=0.0, max_tokens=0):
        self.prompts.append(user)
        return '{"answer_1": 7, "answer_2": 4}', {"finish_reason": "stop"}


def test_judge_pair_symmetric():
    print("judge_pair carries notes symmetrically and returns a verdict")
    chat = _ScriptedChat()
    with_wrap = "Pay $3,000 + $3,000 + $5,000 = $12,000."     # wrong (==11,000)
    without_wrap = "Pay $4,000 + $4,000 + $4,000 = $12,000."  # correct
    v = J.judge_pair(chat, "task", "Part", "do it", with_wrap, without_wrap)
    check("verdict has two scores", 0 <= v.score_with <= 10 and 0 <= v.score_without <= 10)
    check("two orderings asked", len(chat.prompts) == 2)
    # The wrong answer's note must appear in both prompts, once each.
    appears = sum("11,000" in p for p in chat.prompts)
    check("wrong-answer note present in both orderings", appears == 2)
    # The correct answer never produces a note.
    check("correct answer produces no note", all("but 12,000" not in p for p in chat.prompts))


def main():
    print("Judge arithmetic-check self-test\n")
    test_checker_flags()
    test_checker_silent()
    test_regression_1100_vs_1200()
    test_prompt_embeds()
    test_judge_pair_symmetric()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        return 1
    print("All judge arithmetic-check checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
