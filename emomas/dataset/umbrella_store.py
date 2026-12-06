"""
Umbrella & Guardrails protocol traces in the pod's own dataset database.

`generate_umbrella_traces` draws scenarios from this pod's emomas_master_dataset,
runs the protocol (`umbrella.py`) over them, and writes one episode row plus one
row per tick per layer into two new tables next to the master dataset:

  emomas_umbrella_episode   one per run: seed, params, the scenarios used, and
                            the summary counts (shifts, absorbed signals,
                            escalations, tightenings, deals)
  emomas_umbrella_tick      worker = -1: the umbrella's CUSUM step
                            (y_t, ln BF_t, L_t, shifted, ψ)
                            worker = i: worker i's step (guardrail mask, masked
                            prior, Thompson sample, utilities, chosen move,
                            outcome, surprisal, escalation, KL, tightening)

The master dataset itself is not changed: no new source_origin, no change to
sampling or harvesting (CLAUDE.md §6). Each tick row references the scenario's
global_id, so a trace can be joined back to the envelope row it ran on.

`export_umbrella_jsonl` writes one JSON object per episode under the versioned
schema EXPORT_SCHEMA, numbers and move names only: no scenario text, no
character prose, no objective ids. It is a plain file in the pod's own
filesystem for whatever orchestrator reads it; nothing here sends it anywhere.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .store import UnifiedDatasetLoader, _json_value
from .umbrella import MOVE_NAMES, PROTOCOL_VERSION, ProtocolParams, run_episode

EXPORT_SCHEMA = "emomas.umbrella_trace/v1"

_EPISODE_DDL = """
CREATE TABLE IF NOT EXISTS emomas_umbrella_episode (
    episode_id        TEXT PRIMARY KEY,
    protocol_version  TEXT NOT NULL,
    seed              BIGINT NOT NULL,
    params            {json} NOT NULL,
    scenario_ids      {json} NOT NULL,
    n_workers         INTEGER NOT NULL CHECK (n_workers > 0),
    n_ticks           INTEGER NOT NULL CHECK (n_ticks > 0),
    shifts            INTEGER NOT NULL,
    absorbed          INTEGER NOT NULL,
    escalations       INTEGER NOT NULL,
    tightenings       INTEGER NOT NULL,
    violations        INTEGER NOT NULL,
    deals             INTEGER NOT NULL,
    summary           {json} NOT NULL,
    created_unix_ms   BIGINT NOT NULL
);
"""

_TICK_DDL = """
CREATE TABLE IF NOT EXISTS emomas_umbrella_tick (
    episode_id          TEXT NOT NULL REFERENCES emomas_umbrella_episode(episode_id),
    tick                INTEGER NOT NULL CHECK (tick >= 0),
    worker              INTEGER NOT NULL CHECK (worker >= -1),
    scenario_global_id  TEXT REFERENCES emomas_master_dataset(global_id),
    action              TEXT,
    outcome             INTEGER CHECK (outcome IN (0, 1)),
    surprisal           DOUBLE PRECISION,
    escalated           INTEGER CHECK (escalated IN (0, 1)),
    state               {json} NOT NULL,
    PRIMARY KEY (episode_id, tick, worker),
    -- the umbrella row (worker = -1) has no move; a worker row always has one
    CHECK ((worker = -1) = (action IS NULL))
);
"""

_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_umb_tick_scn ON emomas_umbrella_tick(scenario_global_id);",
]


def apply_umbrella_schema(conn, backend: str = "sqlite") -> None:
    """Create the two trace tables (after apply_schema: they reference the master dataset)."""
    if backend not in ("sqlite", "postgres"):
        raise ValueError(f"unknown backend {backend!r}")
    json_type = "JSONB" if backend == "postgres" else "TEXT"
    cur = conn.cursor()
    cur.execute(_EPISODE_DDL.replace("{json}", json_type))
    cur.execute(_TICK_DDL.replace("{json}", json_type))
    for ix in _INDEXES:
        cur.execute(ix)
    conn.commit()


class DuplicateEpisode(Exception):
    """This (seed, scenarios, params) episode is already stored."""


def _round(x: Any) -> Any:
    if isinstance(x, float):
        return round(x, 6)
    if isinstance(x, list):
        return [_round(v) for v in x]
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    return x


def episode_id_for(seed: int, scenario_ids: Sequence[str], params: ProtocolParams) -> str:
    """Deterministic id, so re-running the same generation is a no-op, not a duplicate."""
    key = json.dumps({"v": PROTOCOL_VERSION, "seed": seed, "s": list(scenario_ids),
                      "p": params.as_dict()}, sort_keys=True)
    return "umb:" + hashlib.sha256(key.encode()).hexdigest()[:16]


def scenario_difficulty(target_value: Optional[float], opponent_demand: Any) -> float:
    """0 (easy) .. 1 (hard): how far the opponent's demand sits from the target,
    relative to the target. An 'N/A' or missing demand is middling (0.5)."""
    try:
        d = float(opponent_demand)
        t = float(target_value)
    except (TypeError, ValueError):
        return 0.5
    if t == 0:
        return 0.5
    return max(0.0, min(1.0, abs(d - t) / abs(t)))


def _scenario_pool(loader: UnifiedDatasetLoader, dataset_id: Optional[str]) -> List[Dict]:
    q = "SELECT global_id, target_value, opponent_demand FROM emomas_master_dataset"
    args: tuple = ()
    if dataset_id:
        q += f" WHERE dataset_id = {loader._ph}"
        args = (dataset_id,)
    q += " ORDER BY global_id"
    cur = loader.conn.cursor()
    cur.execute(q, args)
    rows = [{"global_id": g, "difficulty": scenario_difficulty(t, d)}
            for g, t, d in cur.fetchall()]
    loader._end_read()
    return rows


def store_episode(loader: UnifiedDatasetLoader, episode_id: str, seed: int,
                  scenarios: Sequence[Dict], params: ProtocolParams, result: Dict) -> int:
    """One transaction: the episode row and every tick row. Returns tick rows written."""
    ph = loader._ph
    s = result["summary"]
    cur = loader.conn.cursor()
    try:
        cur.execute(
            "INSERT INTO emomas_umbrella_episode (episode_id, protocol_version, seed, params, "
            "scenario_ids, n_workers, n_ticks, shifts, absorbed, escalations, tightenings, "
            "violations, deals, summary, created_unix_ms) VALUES "
            f"({', '.join([ph] * 15)})",
            (episode_id, PROTOCOL_VERSION, int(seed), json.dumps(params.as_dict()),
             json.dumps([sc["global_id"] for sc in scenarios]), s["n_workers"], s["n_ticks"],
             s["shifts"], s["absorbed"], s["escalations"], s["tightenings"], s["violations"],
             s["deals"], json.dumps(_round(s)), int(time.time() * 1000)))
        sql = ("INSERT INTO emomas_umbrella_tick (episode_id, tick, worker, scenario_global_id, "
               f"action, outcome, surprisal, escalated, state) VALUES ({', '.join([ph] * 9)})")
        n = 0
        for u in result["umbrella"]:
            cur.execute(sql, (episode_id, u["tick"], -1, None, None, None, None, None,
                              json.dumps(_round(u))))
            n += 1
        for i, log in enumerate(result["workers"]):
            gid = scenarios[i]["global_id"]
            for step in log:
                cur.execute(sql, (episode_id, step["tick"], i, gid, step["action"],
                                  step["outcome"], round(step["surprisal"], 6),
                                  1 if step["escalate"] else 0, json.dumps(_round(step))))
                n += 1
        loader.conn.commit()
    except Exception as exc:
        loader.conn.rollback()
        if episode_exists(loader, episode_id):
            raise DuplicateEpisode(episode_id) from exc
        raise
    return n


def episode_exists(loader: UnifiedDatasetLoader, episode_id: str) -> bool:
    cur = loader.conn.cursor()
    cur.execute(f"SELECT 1 FROM emomas_umbrella_episode WHERE episode_id = {loader._ph}",
                (episode_id,))
    found = cur.fetchone() is not None
    loader._end_read()
    return found


def generate_umbrella_traces(loader: UnifiedDatasetLoader, episodes: int, n_workers: int = 3,
                             seed: int = 0, dataset_id: Optional[str] = None,
                             params: Optional[ProtocolParams] = None) -> Dict[str, int]:
    """Run `episodes` umbrella episodes of `n_workers` workers each over scenarios
    drawn (deterministically for `seed`) from this pod's own master dataset, and
    store them. Re-running with the same arguments skips what is already stored."""
    P = params or ProtocolParams()
    pool = _scenario_pool(loader, dataset_id)
    if len(pool) < n_workers:
        raise ValueError(f"need at least {n_workers} scenarios, dataset has {len(pool)}")
    rng = random.Random(seed)
    out = {"stored": 0, "skipped": 0, "tick_rows": 0}
    for _ in range(episodes):
        ep_seed = rng.randrange(2**31)
        scenarios = rng.sample(pool, n_workers)
        eid = episode_id_for(ep_seed, [s["global_id"] for s in scenarios], P)
        if episode_exists(loader, eid):
            out["skipped"] += 1
            continue
        result = run_episode(scenarios, ep_seed, P)
        try:
            out["tick_rows"] += store_episode(loader, eid, ep_seed, scenarios, P, result)
            out["stored"] += 1
        except DuplicateEpisode:
            out["skipped"] += 1
    return out


def iter_export_records(loader: UnifiedDatasetLoader) -> Iterable[Dict]:
    """One EXPORT_SCHEMA record per stored episode, ticks nested, ordered by id."""
    ph = loader._ph
    cur = loader.conn.cursor()
    cur.execute("SELECT episode_id, protocol_version, seed, params, scenario_ids, summary "
                "FROM emomas_umbrella_episode ORDER BY episode_id")
    eps = cur.fetchall()
    loader._end_read()
    for eid, ver, seed, params, sids, summary in eps:
        cur = loader.conn.cursor()
        cur.execute(f"SELECT tick, worker, state FROM emomas_umbrella_tick "
                    f"WHERE episode_id = {ph} ORDER BY worker, tick", (eid,))
        ticks = cur.fetchall()
        cur.execute("SELECT global_id, dataset_id, utility_direction, metric_unit "
                    f"FROM emomas_master_dataset WHERE global_id IN "
                    f"({', '.join([ph] * len(_json_value(sids)))})", tuple(_json_value(sids)))
        meta = {g: {"dataset_id": d, "utility_direction": u, "metric_unit": m}
                for g, d, u, m in cur.fetchall()}
        loader._end_read()
        sid_list = _json_value(sids)
        umbrella = [_json_value(s) for t, w, s in ticks if w == -1]
        workers = []
        for i, gid in enumerate(sid_list):
            workers.append({"worker": i, "scenario_global_id": gid, **meta.get(gid, {}),
                            "ticks": [_json_value(s) for t, w, s in ticks if w == i]})
        yield {"schema": EXPORT_SCHEMA, "protocol_version": ver, "episode_id": eid,
               "seed": int(seed), "moves": list(MOVE_NAMES), "params": _json_value(params),
               "summary": _json_value(summary), "umbrella": umbrella, "workers": workers}


def export_umbrella_jsonl(loader: UnifiedDatasetLoader, path: str) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for rec in iter_export_records(loader):
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            n += 1
    return n
