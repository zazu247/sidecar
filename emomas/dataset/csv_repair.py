"""
Tolerant reader for the EmoMAS benchmark CSVs.

Several upstream CSVs contain free-text fields with unquoted commas
("Severe chest pain, inability to work"), so a plain csv.DictReader shifts every
later column. The fragments an unquoted comma produces start with a space, so a
too-long row is repaired by merging exactly `excess` of those fragments back
into the field before them. Each candidate merge is checked against per-column
validators (numbers, clock times, yes/no); a row is kept only when exactly one
merge validates. Rows that are too short or ambiguous are skipped and counted,
never guessed.

One documented exception: a dataset may name a `missing_col` it is known to
lack in a block of source rows (healthcare rows 35-100 have no
Surgeon_Availability_Reason). When every fragment is merged and the row is
exactly one column short, that column is filled with "" — counted separately
as `repaired_missing_column` so it stays visible.
"""

import csv
import itertools
import re
from typing import Callable, Dict, Iterator, List, Optional, Tuple

_CLOCK_RE = re.compile(r"^\s*\d{1,2}(:\d{2})?\s*(AM|PM)\s*$", re.I)
_NUM_RE = re.compile(r"^\s*-?[\d,]*\.?\d+\s*%?\s*$")

VALIDATORS: Dict[str, Callable[[str], bool]] = {
    "number": lambda s: bool(_NUM_RE.match(s.replace("$", ""))),
    "clock": lambda s: bool(_CLOCK_RE.match(s)),
    "clock_or_na": lambda s: bool(_CLOCK_RE.match(s)) or s.strip().upper().startswith("N/A"),
    "yesno": lambda s: s.strip().lower() in ("yes", "no"),
    "nonempty": lambda s: bool(s.strip()),
}

# The most fragments a single row may need merged; beyond this the row is
# treated as unrepairable rather than searched exhaustively.
_MAX_EXCESS = 8

STATUSES = ("clean", "repaired", "repaired_missing_column", "short", "unrepairable")


def _valid(fields: List[str], header: List[str], checks: Dict[str, str]) -> bool:
    idx = {h: i for i, h in enumerate(header)}
    for col, kind in checks.items():
        i = idx.get(col)
        if i is None:
            continue
        if not VALIDATORS[kind](fields[i]):
            return False
    return True


def _merge(fields: List[str], merge_at: Tuple[int, ...]) -> List[str]:
    out: List[str] = []
    for i, f in enumerate(fields):
        if i in merge_at and out:
            out[-1] = out[-1] + "," + f
        else:
            out.append(f)
    return out


def _fragments(fields: List[str]) -> List[int]:
    return [i for i, f in enumerate(fields) if i > 0 and f.startswith(" ")]


def _fill_missing(fields: List[str], header: List[str], checks: Dict[str, str],
                  missing_col: Optional[str]) -> Optional[List[str]]:
    if not missing_col or missing_col not in header:
        return None
    full = _merge(fields, tuple(_fragments(fields)))
    if len(full) != len(header) - 1:
        return None
    i = header.index(missing_col)
    filled = full[:i] + [""] + full[i:]
    return filled if _valid(filled, header, checks) else None


def _realign(fields: List[str], header: List[str],
             checks: Dict[str, str]) -> Tuple[Optional[List[str]], str]:
    n = len(header)
    if len(fields) == n:
        return (fields, "clean") if _valid(fields, header, checks) else (None, "unrepairable")
    if len(fields) < n:
        return None, "short"
    candidates = _fragments(fields)
    excess = len(fields) - n
    if excess > _MAX_EXCESS or len(candidates) < excess:
        return None, "unrepairable"
    valid = []
    for combo in itertools.combinations(candidates, excess):
        merged = _merge(fields, combo)
        if len(merged) == n and _valid(merged, header, checks):
            valid.append(merged)
    if not valid:
        return None, "unrepairable"
    # Prefer repairs that leave no field starting with a stray fragment space.
    tidy = [v for v in valid if not any(f.startswith(" ") for f in v[1:])]
    pool = tidy or valid
    if len({tuple(v) for v in pool}) != 1:
        return None, "unrepairable"                   # ambiguous: several valid repairs
    return pool[0], "repaired"


def repair(fields: List[str], header: List[str], checks: Dict[str, str],
           missing_col: Optional[str] = None) -> Tuple[Optional[List[str]], str]:
    """Realign a row to `header`. Returns (row, status), status in STATUSES;
    row is None for "short" / "unrepairable"."""
    row, status = _realign(fields, header, checks)
    if row is None:
        filled = _fill_missing(fields, header, checks, missing_col)
        if filled is not None:
            return filled, "repaired_missing_column"
    return row, status


def repair_row(fields: List[str], header: List[str], checks: Dict[str, str],
               missing_col: Optional[str] = None) -> Optional[List[str]]:
    """Return the row realigned to `header`, or None if it can't be done safely."""
    return repair(fields, header, checks, missing_col)[0]


def read_rows(path: str, checks: Dict[str, str],
              stats: Optional[Dict[str, int]] = None,
              missing_col: Optional[str] = None) -> Iterator[Dict[str, str]]:
    """Yield dict rows keyed by header, repairing unquoted-comma damage.

    `stats` (if given) is filled with counts: clean, repaired,
    repaired_missing_column, skipped_short, skipped_unrepairable.
    """
    st = stats if stats is not None else {}
    for k in ("clean", "repaired", "repaired_missing_column",
              "skipped_short", "skipped_unrepairable"):
        st.setdefault(k, 0)
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        for fields in reader:
            if not any(f.strip() for f in fields):
                continue                              # blank line
            fixed, status = repair(fields, header, checks, missing_col)
            if fixed is None:
                st["skipped_" + status] += 1
                continue
            st[status] += 1
            yield dict(zip(header, (f.strip() for f in fixed)))
