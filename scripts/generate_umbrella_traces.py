"""
Generate Umbrella & Guardrails Bayesian protocol traces into one node's dataset,
and optionally export them as JSONL (schema emomas.umbrella_trace/v1).

  python scripts/generate_umbrella_traces.py --dsn postgresql://... --episodes 200
  python scripts/generate_umbrella_traces.py --sqlite PATH --seed-dataset --episodes 50 \\
      --export experiments/umbrella/traces.jsonl

The node's own scenarios (emomas_master_dataset) are the workers' scenarios.
--seed-dataset seeds the benchmark CSVs first when the dataset is empty.
Re-running with the same --seed and --episodes adds nothing (episode ids are
deterministic). The export is a local file; nothing is sent anywhere.
"""

import argparse
import logging
import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "emomas"))

from dataset import (ProtocolParams, UnifiedDatasetLoader, apply_schema,  # noqa: E402
                     export_umbrella_jsonl, generate_umbrella_traces, seed_all)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    db = ap.add_mutually_exclusive_group(required=True)
    db.add_argument("--dsn", help="this node's own Postgres DSN")
    db.add_argument("--sqlite", help="a local SQLite file (checks / offline runs)")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--workers", type=int, default=3, help="workers per umbrella episode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset-id", help="draw scenarios from one dataset only (e.g. debt)")
    ap.add_argument("--ticks", type=int, default=ProtocolParams.n_ticks)
    ap.add_argument("--seed-dataset", action="store_true",
                    help="seed the benchmark CSVs first if the dataset is empty")
    ap.add_argument("--export", help="write every stored episode to this JSONL file")
    a = ap.parse_args(argv)

    if a.dsn:
        import psycopg
        conn = psycopg.connect(a.dsn)
        apply_schema(conn, backend="postgres")
        loader = UnifiedDatasetLoader(conn, paramstyle="format")
    else:
        conn = sqlite3.connect(a.sqlite)
        apply_schema(conn, backend="sqlite")
        loader = UnifiedDatasetLoader(conn, paramstyle="qmark")

    if a.seed_dataset and loader.count() == 0:
        logging.getLogger("dataset.seeder").setLevel(logging.ERROR)
        print(f"[umbrella] seeded {seed_all(loader, seed=a.seed)}")

    out = generate_umbrella_traces(loader, a.episodes, n_workers=a.workers, seed=a.seed,
                                   dataset_id=a.dataset_id,
                                   params=ProtocolParams(n_ticks=a.ticks))
    print(f"[umbrella] episodes stored={out['stored']} skipped={out['skipped']} "
          f"tick rows={out['tick_rows']}")
    if a.export:
        os.makedirs(os.path.dirname(os.path.abspath(a.export)), exist_ok=True)
        n = export_umbrella_jsonl(loader, a.export)
        print(f"[umbrella] exported {n} episodes -> {a.export}")
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
