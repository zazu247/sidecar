"""
Write the verifier's live objective queues (proposals/pod_loop/DESIGN.md).

One JSONL line per Objective. Each node gets its own debt scenarios (no two
nodes share a scenario index), and the target is the scenario's creditor
target days, the same number the pod reads from the CSV.

  python scripts/make_objectives.py                    # 1 per node -> objectives/live.jsonl
  python scripts/make_objectives.py --per-node 3 --start 10
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "emomas"), ROOT]

from verifier.command import Objective  # noqa: E402

NODES = ("node_a", "node_b", "node_c")


def build(per_node: int, start: int, stamp: str):
    from utils.preprocessing import preprocess_debt_scenarios
    need = start + per_node * len(NODES)
    scen = preprocess_debt_scenarios(os.path.join(ROOT, "emomas", "data", "credit_recovery_scenarios.csv"),
                                     n_scenarios=need)
    if len(scen) < need:
        raise SystemExit(f"only {len(scen)} debt scenarios; need {need}")
    out = []
    for i in range(per_node):
        for j, node in enumerate(NODES):
            idx = start + i * len(NODES) + j
            out.append(Objective(f"live:debt:{idx}:{node}:{stamp}", node, "debt", "debt", idx,
                                 float(scen[idx]["seller"]["target_price"]), "lower_is_better", "days"))
    return out


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-node", type=int, default=1)
    ap.add_argument("--start", type=int, default=0, help="first debt scenario index")
    ap.add_argument("--out", default=os.path.join(ROOT, "objectives", "live.jsonl"))
    a = ap.parse_args(argv)
    objs = build(a.per_node, a.start, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for o in objs:
            fh.write(json.dumps(o.__dict__) + "\n")
    print(f"wrote {len(objs)} objectives to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
