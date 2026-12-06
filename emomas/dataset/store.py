"""
UnifiedDatasetLoader — read/write the emomas_master_dataset, plus the backward
ancestor-lineage query and epoch-weighted stratified sampling.

Backend-agnostic over a DB-API 2.0 connection: SQLite ('?') for tests here,
psycopg ('%s') for the pod's own Postgres. Pass paramstyle accordingly.
JSON columns come back as str from SQLite and already decoded from Postgres
JSONB; every reader here accepts both.
"""

import json
import random
import time
from typing import Any, Dict, List, Optional, Sequence

from .envelope import CanonicalRow, COLUMNS

# Per-row base weight of each stratum. scenario_win rows are the empirical
# wins; win_counterfactual rows are synthetic variations of them, so they get
# less weight than the wins they derive from (CLAUDE.md §6: synthetic rows must
# never drown out empirical wins). scenario_near_miss rows are empirical hard
# negatives (failure-mode mining): weighted above the counterfactuals so they
# are seen, but below the empirical wins so survivorship-corrected replay still
# leads with wins; near_miss_counterfactual mirrors win_counterfactual.
DEFAULT_STRATUM_WEIGHTS: Dict[str, float] = {
    "skill_seed": 1.0,
    "scenario_win": 3.0,
    "win_counterfactual": 1.0,
    "scenario_near_miss": 2.0,
    "near_miss_counterfactual": 1.0,
}

# Each synthetic stratum is capped at the mass of the empirical stratum it was
# derived from, so synthesized variations can never be drawn more often than the
# empirical rows they came from (CLAUDE.md §6).
_SYNTH_CAP = {
    "win_counterfactual": "scenario_win",
    "near_miss_counterfactual": "scenario_near_miss",
}


class _Key:
    __slots__ = ("global_id", "source_origin", "evolution_epoch")

    def __init__(self, global_id, source_origin, evolution_epoch):
        self.global_id, self.source_origin = global_id, source_origin
        self.evolution_epoch = int(evolution_epoch or 0)


def _json_value(v):
    if isinstance(v, (bytes, bytearray, memoryview)):
        v = bytes(v).decode("utf-8")
    if isinstance(v, str):
        return json.loads(v)
    return v                       # already decoded (Postgres JSONB)


class DuplicateHarvest(Exception):
    """This objective's win was already harvested (emomas_harvest_log)."""


class UnifiedDatasetLoader:
    def __init__(self, conn, paramstyle: str = "qmark"):
        self.conn = conn
        self._ph = "?" if paramstyle == "qmark" else "%s"

    # ---- write ----
    def _insert_sql(self) -> str:
        cols = ", ".join(COLUMNS)
        marks = ", ".join([self._ph] * len(COLUMNS))
        return f"INSERT INTO emomas_master_dataset ({cols}) VALUES ({marks})"

    def insert(self, row: CanonicalRow) -> str:
        self.insert_many([row])
        return row.global_id

    def insert_many(self, rows: Sequence[CanonicalRow]) -> int:
        """Insert all rows in one transaction: either every row lands or none."""
        if not rows:
            return 0
        sql = self._insert_sql()
        cur = self.conn.cursor()
        try:
            for r in rows:
                cur.execute(sql, r.to_db_tuple())
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return len(rows)

    def harvest_logged(self, objective_id: str) -> bool:
        cur = self.conn.cursor()
        cur.execute(f"SELECT 1 FROM emomas_harvest_log WHERE objective_id = {self._ph}",
                    (objective_id,))
        found = cur.fetchone() is not None
        self._end_read()
        return found

    def commit_harvest(self, rows: Sequence[CanonicalRow], harvested_global_id: str,
                       objective_id: Optional[str] = None, mark_winning: bool = True) -> int:
        """One transaction: log the objective (if given), insert the harvested rows,
        and (for a win harvest) flag the harvested row as winning. A second harvest
        of the same objective hits the log's primary key, rolls back and raises
        DuplicateHarvest.

        `mark_winning` is False for a near-miss harvest: a near-miss row is a hard
        negative, never a win, so it is logged and traversed but its is_winning
        stays 0. The harvest log's winning_global_id column records whichever row
        was harvested from (win or near-miss)."""
        cur = self.conn.cursor()
        try:
            if objective_id:
                cur.execute(f"INSERT INTO emomas_harvest_log (objective_id, winning_global_id, "
                            f"inserted_count, harvested_unix_ms) VALUES "
                            f"({self._ph}, {self._ph}, {self._ph}, {self._ph})",
                            (objective_id, harvested_global_id, len(rows), int(time.time() * 1000)))
            sql = self._insert_sql()
            for r in rows:
                cur.execute(sql, r.to_db_tuple())
            if mark_winning:
                cur.execute(f"UPDATE emomas_master_dataset SET is_winning = 1 "
                            f"WHERE global_id = {self._ph}", (harvested_global_id,))
            self.conn.commit()
        except Exception as exc:
            self.conn.rollback()
            if objective_id and self.harvest_logged(objective_id):
                raise DuplicateHarvest(objective_id) from exc
            raise
        return len(rows)

    def seed_ids_by_payload(self, dataset_id: str, key: str) -> Dict[str, str]:
        """{domain_payload[key]: global_id} for this dataset's skill_seed rows."""
        cur = self.conn.cursor()
        cur.execute(f"SELECT global_id, domain_payload FROM emomas_master_dataset "
                    f"WHERE dataset_id = {self._ph} AND source_origin = 'skill_seed'", (dataset_id,))
        out = {}
        for gid, payload in cur.fetchall():
            v = (_json_value(payload) or {}).get(key)
            if v not in (None, ""):
                out[str(v)] = gid
        self._end_read()
        return out

    def mark_winning(self, global_id: str) -> None:
        cur = self.conn.cursor()
        cur.execute(f"UPDATE emomas_master_dataset SET is_winning = 1 "
                    f"WHERE global_id = {self._ph}", (global_id,))
        self.conn.commit()

    # ---- read ----
    def _end_read(self) -> None:
        """Close the implicit read transaction. On Postgres (psycopg, autocommit
        off) a SELECT opens a transaction that stays "idle in transaction" until
        commit, holding locks that block DDL and vacuum in a long-lived pod."""
        commit = getattr(self.conn, "commit", None)
        if commit is not None:
            commit()

    def _rowdict(self, cur, record) -> Dict[str, Any]:
        names = [d[0] for d in cur.description]
        return dict(zip(names, record))

    def get(self, global_id: str) -> Optional[CanonicalRow]:
        cur = self.conn.cursor()
        cur.execute(f"SELECT * FROM emomas_master_dataset WHERE global_id = {self._ph}",
                    (global_id,))
        rec = cur.fetchone()
        row = CanonicalRow.from_db_row(self._rowdict(cur, rec)) if rec else None
        self._end_read()
        return row

    def count(self, dataset_id: Optional[str] = None,
              source_origin: Optional[str] = None) -> int:
        q = "SELECT COUNT(*) FROM emomas_master_dataset WHERE 1=1"
        args: List[Any] = []
        if dataset_id:
            q += f" AND dataset_id = {self._ph}"
            args.append(dataset_id)
        if source_origin:
            q += f" AND source_origin = {self._ph}"
            args.append(source_origin)
        cur = self.conn.cursor()
        cur.execute(q, tuple(args))
        n = cur.fetchone()[0]
        self._end_read()
        return n

    def all_embeddings(self, dataset_id: Optional[str] = None) -> List[List[float]]:
        q = "SELECT embedding FROM emomas_master_dataset WHERE embedding IS NOT NULL"
        args: List[Any] = []
        if dataset_id:
            q += f" AND dataset_id = {self._ph}"
            args.append(dataset_id)
        cur = self.conn.cursor()
        cur.execute(q, tuple(args))
        out = [_json_value(r[0]) for r in cur.fetchall()]
        self._end_read()
        return out

    # ---- backward lineage (portable recursive CTE) ----
    def ancestor_lineage(self, winning_global_id: str) -> List[str]:
        """Direct ancestor chain from the winning node up to the root."""
        sql = f"""
        WITH RECURSIVE anc(global_id, parent_global_id, depth) AS (
            SELECT global_id, parent_global_id, 0
              FROM emomas_master_dataset WHERE global_id = {self._ph}
            UNION ALL
            SELECT m.global_id, m.parent_global_id, anc.depth + 1
              FROM emomas_master_dataset m
              JOIN anc ON m.global_id = anc.parent_global_id
        )
        SELECT global_id FROM anc ORDER BY depth;
        """
        cur = self.conn.cursor()
        cur.execute(sql, (winning_global_id,))
        out = [r[0] for r in cur.fetchall()]
        self._end_read()
        return out

    # ---- epoch-weighted stratified sampling ----
    def sample(self, k: int, seed: Optional[int] = None,
               empirical_boost: Optional[float] = None,
               stratum_weights: Optional[Dict[str, float]] = None) -> List[CanonicalRow]:
        """Two-stage stratified sample without replacement.

        Stage 1 picks a stratum (source_origin) with probability proportional to
        its remaining mass = per-row weight x rows left. The win_counterfactual
        mass is capped at the scenario_win mass, so synthetic counterfactuals
        can never be drawn more often than the empirical wins they came from.
        Stage 2 picks a row inside the stratum, favouring newer epochs.

        `empirical_boost` (kept for backward compatibility) overrides the
        scenario_win weight.
        """
        w = dict(DEFAULT_STRATUM_WEIGHTS)
        if stratum_weights:
            w.update(stratum_weights)
        if empirical_boost is not None:
            w["scenario_win"] = empirical_boost

        rng = random.Random(seed)
        cur = self.conn.cursor()
        # Only the three light columns the draw needs; full rows (JSON payloads,
        # embeddings) are fetched for the k chosen ids only.
        cur.execute("SELECT global_id, source_origin, evolution_epoch FROM emomas_master_dataset")
        rows = [_Key(*rec) for rec in cur.fetchall()]
        self._end_read()
        if not rows or k <= 0:
            return []
        max_epoch = max(r.evolution_epoch for r in rows) or 1

        strata: Dict[str, List["_Key"]] = {}
        for r in rows:
            strata.setdefault(r.source_origin, []).append(r)
        # deterministic order for a given seed regardless of DB row order
        for lst in strata.values():
            lst.sort(key=lambda r: r.global_id)

        def mass() -> Dict[str, float]:
            ms = {s: w.get(s, 1.0) * len(lst) for s, lst in strata.items() if lst}
            for synth, empirical in _SYNTH_CAP.items():
                if synth in ms:
                    ms[synth] = min(ms[synth], ms.get(empirical, 0.0))
                    if ms[synth] <= 0:
                        del ms[synth]
            return ms

        def pick(items, weights):
            total = sum(weights)
            x = rng.uniform(0, total)
            acc = 0.0
            for i, wt in enumerate(weights):
                acc += wt
                if x <= acc:
                    return i
            return len(items) - 1

        chosen: List[_Key] = []
        for _ in range(min(k, len(rows))):
            ms = mass()
            if not ms:
                break            # only capped-out counterfactuals remain
            names_s = sorted(ms)
            s = names_s[pick(names_s, [ms[n] for n in names_s])]
            lst = strata[s]
            i = pick(lst, [1.0 + r.evolution_epoch / max_epoch for r in lst])
            chosen.append(lst.pop(i))
        return self._fetch([c.global_id for c in chosen])

    def _fetch(self, ids: List[str]) -> List[CanonicalRow]:
        """Full rows for `ids`, in the order given."""
        out: Dict[str, CanonicalRow] = {}
        cur = self.conn.cursor()
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            cur.execute(f"SELECT * FROM emomas_master_dataset WHERE global_id IN "
                        f"({', '.join([self._ph] * len(chunk))})", tuple(chunk))
            names = [d[0] for d in cur.description]
            for rec in cur.fetchall():
                row = CanonicalRow.from_db_row(dict(zip(names, rec)))
                out[row.global_id] = row
        self._end_read()
        return [out[g] for g in ids]
