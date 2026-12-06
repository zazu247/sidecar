"""
What do the 4 benchmark CSVs actually teach? (read-only audit)

  python scripts/audit_benchmark_csvs.py

For each dataset it seeds an in-memory copy of the master dataset and reports:
  - envelope-complete rows: numeric T_i > 0, opponent demand (number or the ~8%
    "N/A" sentinel), utility direction, and all 4 psychological keys non-empty;
  - outcome evidence in the source row, classed as
        win        an agreed / accepted result is recorded,
        failure    a refusal / breakdown is recorded,
        none       the row is a scenario only (no outcome column),
        ambiguous  an outcome-like column exists but doesn't say who won;
  - a feasibility hint derived from the numbers (e.g. endurance vs ETA), which is
    NOT an outcome and is reported separately.
"""

import collections
import json
import os
import re
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "emomas"))

from dataset import apply_schema, UnifiedDatasetLoader, seed_all, MAPPINGS, PSYCH_KEYS  # noqa: E402
from dataset.csv_repair import read_rows  # noqa: E402
from dataset.seeder import _DATA_DIR, _num, _bedtime  # noqa: E402

# healthcare Decision_Point, from the hospital's side (lower wait is better)
WIN = re.compile(r"^accepted (expedited|transfer)", re.I)            # hospital's offer taken
STATUS_QUO = re.compile(r"^accepted original", re.I)                 # agreed, no improvement
FAIL = re.compile(r"declin|^wait|seeking|pursuing|delayed|on hold|trying|using|treating|"
                  r"under care", re.I)


def classify_outcome(name, src):
    if name == "healthcare":
        d = src.get("Decision_Point", "")
        if WIN.search(d):
            return "win", d
        if STATUS_QUO.search(d):
            return "agreement_no_gain", d
        if FAIL.search(d):
            return "failure", d
        return "ambiguous", d
    return "none", ""


def feasibility(name, src):
    if name == "disaster":
        e, eta = _num(src.get("Estimated_Survivor_Endurance(minutes)")), _num(src.get("Rescue_Team_ETA(minutes)"))
        if e is None or eta is None:
            return "unknown"
        return "rescue before endurance runs out" if eta <= e else "ETA exceeds endurance"
    if name == "debt":
        c, d = _num(src.get("Creditor Target Days")), _num(src.get("Debtor Target Days"))
        return "unknown" if c is None or d is None else ("gap <= 2x" if d <= 2 * c else "gap > 2x")
    if name == "education":
        r, s = _bedtime(src.get("Robots_Requested_Bedtime")), _bedtime(src.get("Student_Wanted_Bedtime"))
        return "unknown" if r is None or s is None else ("within 1h" if s - r <= 60 else "more than 1h apart")
    if name == "healthcare":
        t = _num(src.get("Estimated_Time_Reduction_If_Accept_Junior_Surgeon(days)"))
        return "unknown" if t is None else ("faster option exists" if t > 0 else "no faster option")
    return "unknown"


def main():
    conn = sqlite3.connect(":memory:")
    apply_schema(conn)
    ld = UnifiedDatasetLoader(conn)
    stats = {}
    seed_all(ld, stats=stats)
    cur = conn.cursor()
    report = {}
    for name, m in MAPPINGS.items():
        src_rows = list(read_rows(os.path.join(_DATA_DIR, m["file"]), m.get("checks", {}),
                                  missing_col=m.get("missing_col")))
        outcomes = collections.Counter()
        examples = collections.defaultdict(list)
        feas = collections.Counter()
        for r in src_rows:
            cls, txt = classify_outcome(name, r)
            outcomes[cls] += 1
            if len(examples[cls]) < 3:
                examples[cls].append(txt or r.get(next(iter(r))))
            feas[feasibility(name, r)] += 1
        cur.execute("SELECT target_value, opponent_demand, utility_direction, psychological_fields, "
                    "is_winning, source_origin FROM emomas_master_dataset WHERE dataset_id=?", (name,))
        rows = cur.fetchall()
        complete = na = 0
        for t, dem, d, pf, _win, _origin in rows:
            pf = json.loads(pf)
            dem_ok = dem == "N/A" or _num(dem) is not None   # numeric, in the target's unit
            na += dem == "N/A"
            if t and t > 0 and dem_ok and d and all(str(pf.get(k, "")).strip() for k in PSYCH_KEYS):
                complete += 1
        report[name] = dict(
            csv_rows=len(src_rows), seeded=len(rows), skipped=100 - len(rows),
            envelope_complete=complete, opponent_demand_na=na,
            seeded_as_win=sum(1 for r in rows if r[4]), origins=dict(collections.Counter(r[5] for r in rows)),
            outcome_evidence=dict(outcomes), outcome_examples=dict(examples),
            feasibility_hint=dict(feas))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
