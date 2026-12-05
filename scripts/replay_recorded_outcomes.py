"""
Replay the recorded outcomes of the everyday domains through the verifier into
one node's dataset. Wins are never inserted directly: each row is scored by the
verifier and the node's own harvester decides (agreement AND reward > 0).

  python scripts/replay_recorded_outcomes.py --dsn postgresql://... --node node_a [--data-dir DIR]
  python scripts/replay_recorded_outcomes.py --sqlite PATH --node node_a  (local check)

The scenarios must already be seeded on that node (seed_all picks the three
domain CSVs up once they are in the data dir). Re-running is a no-op for rows
already harvested (emomas_harvest_log).
"""

import argparse
import json
import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "emomas"))

from dataset import (EVERYDAY_DOMAINS, MAPPINGS, UnifiedDatasetLoader, apply_schema,  # noqa: E402
                     handle_reward_command, recorded_outcomes)
from dataset.seeder import _DATA_DIR  # noqa: E402
from verifier.replay import replay  # noqa: E402


def replay_all(loader, node_id, data_dir=_DATA_DIR, seed=0):
    sink = lambda cmd: handle_reward_command(cmd, loader, node_id, seed=seed)  # noqa: E731
    out = {}
    for ds in EVERYDAY_DOMAINS:
        if not os.path.exists(os.path.join(data_dir, MAPPINGS[ds]["file"])):
            continue
        ids = loader.seed_ids_by_payload(ds, "Case_ID")
        out[ds] = replay(node_id, ds, recorded_outcomes(ds, data_dir), ids, sink)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dsn")
    g.add_argument("--sqlite")
    ap.add_argument("--node", required=True)
    ap.add_argument("--data-dir", default=_DATA_DIR)
    a = ap.parse_args(argv)
    if a.dsn:
        import psycopg
        conn, style = psycopg.connect(a.dsn), "format"
    else:
        conn, style = sqlite3.connect(a.sqlite), "qmark"
        apply_schema(conn, backend="sqlite")
    print(json.dumps(replay_all(UnifiedDatasetLoader(conn, paramstyle=style), a.node, a.data_dir),
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
