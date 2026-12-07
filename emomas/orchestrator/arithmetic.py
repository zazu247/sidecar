"""
Conservative arithmetic / numeric-consistency checker for judged answers.

The blind judge (``judge.py``) scores free-text answers and used to miss
figures that do not add up — e.g. a repayment plan of $3,000 + $3,000 + $5,000
presented as covering a $12,000 debt. This module extracts the *explicit*
numeric claims an answer makes and verifies them, returning short human-readable
notes for the judge to confirm independently.

It is deliberately conservative: it flags only claims the text states outright
(an ``a + b = c`` equation, or an enumerated list of amounts joined by "and" /
"plus" / commas with an explicit "for a total of $T"), never an inference about
what the author "meant". A list containing "or" is treated as alternatives and
never summed. This keeps false positives (which would unfairly sink a score)
near zero while catching the common "totals don't match the parts" error.
"""

from __future__ import annotations

import re
from typing import List, Optional

# A numeric token: optional $, digits with thousands commas, optional decimals.
_NUM = r"\$?\d[\d,]*(?:\.\d+)?"
_TOL = 0.01  # relative tolerance; also an absolute floor of 0.5 below


def _val(token: str) -> Optional[float]:
    t = token.strip().lstrip("$").replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


def _mismatch(computed: float, stated: float) -> bool:
    return abs(computed - stated) > max(0.5, _TOL * abs(stated))


def _fmt(x: float) -> str:
    return f"{x:,.0f}" if abs(x - round(x)) < 1e-9 else f"{x:,.2f}"


# a + b (+ c ...) = total   /   a - b (- c ...) = total  (one operator per chain)
_ADD_EQ = re.compile(
    rf"({_NUM}(?:\s*([+\-])\s*{_NUM})+)\s*=\s*({_NUM})"
)
# a x b (x c ...) = total   (multiplication; ×, x, or *)
_MUL_EQ = re.compile(
    rf"({_NUM}(?:\s*[×x*]\s*{_NUM})+)\s*=\s*({_NUM})"
)
# <list of amounts> ... "for a total of $T" / "totaling $T" / "adds up to $T"
_TOTAL_KW = r"(?:for a total of|totali?ing|totals?|adds? up to|sums? to|comes? to|a total of)"
_LIST_TOTAL = re.compile(
    rf"((?:{_NUM})(?:\s*(?:,|and|plus|\+|&)\s*(?:{_NUM}))+)\s*[,:;]?\s*{_TOTAL_KW}\s*({_NUM})",
    re.I,
)
_TOKEN = re.compile(_NUM)

# Amounts explicitly labelled as payments (so stray numbers like "day 30" or
# "within 7 days" are never summed): "payment/instalment/deposit of $X", "pay $X".
_PAYMENT = re.compile(
    rf"(?:payments?|instal?ments?|instalments?|deposits?)\s+of\s+({_NUM})|"
    rf"(?:\bpay(?:ing|ment)?\b)\s+({_NUM})",
    re.I,
)
# A stated grand total: "(for a) total of $T", "totalling $T", or "$T owed/due".
_TOTAL_OF = re.compile(rf"{_TOTAL_KW}\s*({_NUM})", re.I)
_OWED = re.compile(rf"({_NUM})\s+(?:owed|owing|due|outstanding|in total)", re.I)


def _check_add(expr: str, stated_tok: str) -> Optional[str]:
    # Split on + / - keeping the sign of each term.
    parts = re.split(r"\s*([+\-])\s*", expr.strip())
    total = _val(parts[0])
    if total is None:
        return None
    i = 1
    while i + 1 < len(parts):
        op, term = parts[i], _val(parts[i + 1])
        if term is None:
            return None
        total = total + term if op == "+" else total - term
        i += 2
    stated = _val(stated_tok)
    if stated is None or not _mismatch(total, stated):
        return None
    return (f"the text states \"{expr.strip()} = {stated_tok.strip()}\", but "
            f"{expr.strip()} = {_fmt(total)}")


def _check_mul(expr: str, stated_tok: str) -> Optional[str]:
    terms = [_val(t) for t in re.split(r"\s*[×x*]\s*", expr.strip())]
    if any(t is None for t in terms):
        return None
    prod = 1.0
    for t in terms:
        prod *= t  # type: ignore[arg-type]
    stated = _val(stated_tok)
    if stated is None or not _mismatch(prod, stated):
        return None
    return (f"the text states \"{expr.strip()} = {stated_tok.strip()}\", but "
            f"that product is {_fmt(prod)}")


def _check_list_total(list_expr: str, stated_tok: str) -> Optional[str]:
    if re.search(r"\bor\b", list_expr, re.I):
        return None  # alternatives, not a sum
    amounts = [_val(t) for t in _TOKEN.findall(list_expr)]
    amounts = [a for a in amounts if a is not None]
    if len(amounts) < 2:
        return None
    total = sum(amounts)
    stated = _val(stated_tok)
    if stated is None or not _mismatch(total, stated):
        return None
    joined = " + ".join(_fmt(a) for a in amounts)
    return (f"the amounts {joined} are given as totalling {stated_tok.strip()}, "
            f"but they sum to {_fmt(total)}")


def _check_payments_total(text: str) -> Optional[str]:
    """Sum amounts explicitly labelled as payments and compare to a stated grand
    total. Needs >=2 payments and a total, so it never fires on a single
    "payment of $X per month ... total $Y" multiplier."""
    payments: List[float] = []
    for m in _PAYMENT.finditer(text):
        tok = m.group(1) or m.group(2)
        v = _val(tok)
        if v is not None:
            payments.append(v)
    if len(payments) < 2:
        return None
    mt = _TOTAL_OF.search(text) or _OWED.search(text)
    if not mt:
        return None
    stated = _val(mt.group(1))
    if stated is None:
        return None
    total = sum(payments)
    if not _mismatch(total, stated):
        return None
    joined = " + ".join(_fmt(a) for a in payments)
    return (f"the payments {joined} are given as totalling {mt.group(1).strip()}, "
            f"but they sum to {_fmt(total)}")


def check_arithmetic(text: str, max_notes: int = 5) -> List[str]:
    """Return short notes for explicit numeric claims in ``text`` that do not
    hold. Empty when nothing verifiable is wrong (the common case)."""
    if not text:
        return []
    notes: List[str] = []
    seen = set()

    def add(note: Optional[str]) -> None:
        if note and note not in seen:
            seen.add(note)
            notes.append(note)

    for m in _ADD_EQ.finditer(text):
        add(_check_add(m.group(1), m.group(3)))
    for m in _MUL_EQ.finditer(text):
        add(_check_mul(m.group(1), m.group(2)))
    for m in _LIST_TOTAL.finditer(text):
        add(_check_list_total(m.group(1), m.group(2)))
    # Only try the payments-vs-total heuristic when a tight list match did not
    # already report the same discrepancy, to avoid a duplicate note.
    if not notes:
        add(_check_payments_total(text))

    return notes[:max_notes]
