"""
Validate everyday-domain CSVs before they are used (proposals/everyday_domains/README.md §4)
and set aside a 10 % human-review sample.

  python scripts/validate_domain_csvs.py [DIR [REVIEW_DIR]]
      DIR default: emomas/data; REVIEW_DIR default: proposals/everyday_domains

Checks per file (each failure is listed with its line):
  - strict CSV: pandas reads every line with no repair, exact header
  - numbers parse; ranges: rates 15-200 USD/h, days 0-120, monthly 25-3000 USD
    and never above the balance owed
  - Outcome is agreement | walk_away; Agreed_Value present exactly on agreements,
    in range; Manipulation_Flag yes | no
  - utility sign: the opening demand is worse than the target for the negotiator
    (otherwise there is nothing to negotiate); O_i computed with dataset.utility
  - duplicates: scenario text cosine > 0.88 (dataset.embedding) is reported
  - no out-of-scope content (security / exploit vocabulary)
  - if a Data_Origin column exists (generated files), every row is labeled
Writes review_sample_<domain>.csv (10 %, at least 1 row, stratified over
win / short of target / walk-away) to REVIEW_DIR and prints the outcome mix per file.
"""

import csv
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "emomas"))

import pandas as pd  # noqa: E402
from dataset import MAPPINGS, EVERYDAY_DOMAINS  # noqa: E402
from dataset.embedding import HashingEmbedder, cosine  # noqa: E402
from dataset.utility import compute_utility  # noqa: E402

RANGES = {"freelance_rate": (15, 200), "appointment_booking": (0, 120),
          "tax_payment_plan": (25, 3000)}
OUT_OF_SCOPE = re.compile(r"\b(exploit|payload|pentest|malware|phish|ransom|sql injection|"
                          r"privilege escalation|reverse shell|artex|hexstrike|strix)\b", re.I)
NOT_EMBEDDED = ("Case_ID", "Outcome", "Agreed_Value", "Manipulation_Flag", "Data_Origin")
TAIL = ["Emotional_Trigger", "Objective_Risk", "Compromise_Lever", "Decision_Dilemma",
        "Outcome", "Agreed_Value", "Manipulation_Flag"]


def validate(name, path):
    m = MAPPINGS[name]
    errs, wins, rows_out = [], 0, []
    df = pd.read_csv(path, dtype=str, keep_default_na=False)   # strict: raises on bad lines
    lo, hi = RANGES[name]
    if not set(TAIL) <= set(df.columns):
        errs.append(f"missing columns {sorted(set(TAIL) - set(df.columns))}")
        return errs, 0, len(df), []
    emb = HashingEmbedder()
    vecs = []
    for i, r in df.iterrows():
        line = i + 2
        try:
            t, d = float(r[m["target_col"]]), float(r[m["demand_col"]])
        except ValueError:
            errs.append(f"{line}: target/demand not numeric")
            continue
        for label, v in (("target", t), ("demand", d)):
            if not lo <= v <= hi:
                errs.append(f"{line}: {label} {v} outside {lo}-{hi}")
        if name == "tax_payment_plan" and max(t, d) > float(r["Balance_Owed_USD"]):
            errs.append(f"{line}: monthly payment above the balance owed")
        better_demand = d > t if m["utility_direction"] == "higher_is_better" else d < t
        if better_demand or d == t:
            errs.append(f"{line}: opening demand {d} is not worse than target {t}")
        oc, av = r["Outcome"].strip(), r["Agreed_Value"].strip()
        if oc not in ("agreement", "walk_away"):
            errs.append(f"{line}: Outcome {oc!r}")
        elif oc == "agreement":
            try:
                a = float(av)
                if not lo <= a <= hi:
                    errs.append(f"{line}: agreed {a} outside {lo}-{hi}")
                if name == "tax_payment_plan" and a > float(r["Balance_Owed_USD"]):
                    errs.append(f"{line}: agreed payment above the balance owed")
                wins += compute_utility(t, a, m["utility_direction"]) > 0
            except ValueError:
                errs.append(f"{line}: agreement without a numeric Agreed_Value")
        elif av:
            errs.append(f"{line}: walk_away with an Agreed_Value")
        if r["Manipulation_Flag"].strip() not in ("yes", "no"):
            errs.append(f"{line}: Manipulation_Flag {r['Manipulation_Flag']!r}")
        if "Data_Origin" in df.columns and not r["Data_Origin"].strip():
            errs.append(f"{line}: Data_Origin label missing")
        text = " | ".join(str(v) for v in r.values)
        if OUT_OF_SCOPE.search(text):
            errs.append(f"{line}: out-of-scope wording")
        v = emb(" ".join(str(r[c]) for c in df.columns if c not in NOT_EMBEDDED))
        for j, u in vecs:
            if cosine(v, u) > 0.88:
                errs.append(f"{line}: near-duplicate of line {j} (cosine > 0.88)")
                break
        vecs.append((line, v))
        rows_out.append(r)
    return errs, wins, len(df), rows_out


def _kind(name, r):
    if r["Outcome"] != "agreement":
        return "walk_away"
    m = MAPPINGS[name]
    o = compute_utility(float(r[m["target_col"]]), float(r["Agreed_Value"]), m["utility_direction"])
    return "win" if o > 0 else "short_of_target"


def review_sample(name, df_rows, out_dir, seed=0):
    """10 % of rows (at least 1), stratified over win / short / walk-away so
    the reviewer sees every outcome kind in proportion."""
    rng = random.Random(seed)
    k = max(1, round(0.10 * len(df_rows)))
    groups = {}
    for r in df_rows:
        groups.setdefault(_kind(name, r), []).append(r)
    pick = []
    for g in sorted(groups):
        want = max(1, round(k * len(groups[g]) / len(df_rows)))
        pick += rng.sample(groups[g], min(want, len(groups[g])))
    pick = pick[:max(k, len(groups))]
    path = os.path.join(out_dir, f"review_sample_{name}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(list(df_rows[0].index) + ["Outcome_Kind", "Reviewer_OK", "Reviewer_Note"])
        for r in sorted(pick, key=lambda r: int(r["Case_ID"])):
            w.writerow(list(r.values) + [_kind(name, r), "", ""])
    return path, len(pick)


def main(argv):
    d = argv[0] if argv else os.path.join(ROOT, "emomas", "data")
    review_dir = argv[1] if len(argv) > 1 else os.path.join(ROOT, "proposals", "everyday_domains")
    bad = 0
    for name in EVERYDAY_DOMAINS:
        path = os.path.join(d, MAPPINGS[name]["file"])
        if not os.path.exists(path):
            print(f"{name}: {path} not found, skipped")
            continue
        errs, wins, n, rows = validate(name, path)
        for e in errs:
            print(f"  FAIL {name}:{e}")
        bad += len(errs)
        rpath, k = review_sample(name, rows, review_dir) if rows else ("-", 0)
        mix = {}
        for r in rows:
            mix[_kind(name, r)] = mix.get(_kind(name, r), 0) + 1
        print(f"{name}: {n} rows, {len(errs)} problems, verified-win candidates {wins} "
              f"({wins / n:.0%}); mix {dict(sorted(mix.items()))}; "
              f"manipulated {sum(r['Manipulation_Flag'] == 'yes' for r in rows)}; "
              f"review sample {k} rows -> {rpath}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
