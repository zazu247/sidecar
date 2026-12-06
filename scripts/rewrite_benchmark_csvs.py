"""
Rewrite the EmoMAS benchmark CSVs with proper quoting (docs/bugfix-log-2026-12-05.md item 17).

The upstream files have unquoted commas inside free-text fields, so a strict
CSV reader (pandas) shifts or drops those rows. This script realigns each row
with dataset/csv_repair.py and writes it back with standard CSV quoting, so
every reader sees the same 100 rows.

  python scripts/rewrite_benchmark_csvs.py            # dry run: report only
  python scripts/rewrite_benchmark_csvs.py --write    # rewrite emomas/data/*.csv

Rows csv_repair rejects (their numeric columns hold text such as "Variable" or
"N/A (listed)") are realigned by merging every space-led fragment into the field
before it, and only if that gives exactly the header's column count. The
healthcare rows that lack a column get an empty Surgeon_Availability_Reason
(decision 16). The original files are in emomas-sidecar-defensive.tar.gz.
"""

import argparse
import csv
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "emomas"))

from dataset.csv_repair import repair          # noqa: E402
from dataset.seeder import MAPPINGS, _DATA_DIR  # noqa: E402


def merge_space_led(fields):
    out = []
    for f in fields:
        if out and f.startswith(" "):
            out[-1] = out[-1] + "," + f
        else:
            out.append(f)
    return out


def realign(path, mapping):
    raw = open(path, "rb").read()
    bom = raw.startswith(b"\xef\xbb\xbf")
    eol = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    header, body = rows[0], [r for r in rows[1:] if any(f.strip() for f in r)]
    out, report = [], {"clean": 0, "repaired": 0, "repaired_missing_column": 0, "fallback": 0}
    for line_no, fields in enumerate(body, start=2):
        fixed, status = repair(fields, header, mapping.get("checks", {}), mapping.get("missing_col"))
        if fixed is None:
            merged = merge_space_led(fields)
            if len(merged) != len(header):
                raise SystemExit(f"{path}:{line_no}: cannot realign {len(fields)} fields: {fields}")
            fixed, status = merged, "fallback"
            print(f"  {os.path.basename(path)}:{line_no} realigned by fragment merge "
                  f"(csv_repair rejected it: {fields[3]!r} ...)")
        report[status] += 1
        out.append([f.strip() for f in fixed])
    return header, out, report, bom, eol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    for name, mapping in MAPPINGS.items():
        path = os.path.join(_DATA_DIR, mapping["file"])
        header, rows, report, bom, eol = realign(path, mapping)
        buf = io.StringIO()
        w = csv.writer(buf, quoting=csv.QUOTE_MINIMAL, lineterminator=eol)
        w.writerow(header)
        w.writerows(rows)
        data = buf.getvalue().encode("utf-8")
        if bom:
            data = b"\xef\xbb\xbf" + data
        # the rewritten text must read back strictly, unchanged, with no repair
        back = list(csv.reader(io.StringIO(data.decode("utf-8-sig"), newline="")))
        assert back[0] == header and back[1:] == rows and all(len(r) == len(header) for r in back)
        print(f"{name}: {len(rows)} rows {report}")
        if args.write:
            open(path, "wb").write(data)
    print("written" if args.write else "dry run (pass --write to rewrite)")


if __name__ == "__main__":
    main()
