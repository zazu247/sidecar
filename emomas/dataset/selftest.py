"""
Phase-4 verification. Run from emomas/:  python dataset/selftest.py
(also works from the repo root:          python emomas/dataset/selftest.py)

Uses in-memory SQLite (no Postgres in this container). The schema is portable;
production uses JSONB in each pod's own postgres_a/b/c. Set EMOMAS_TEST_PG_DSN
(and install psycopg or psycopg2) to also run the schema/store round-trip
against a real Postgres; without it that test is reported as SKIPPED.
"""

import logging
import os
import shutil
import sqlite3
import tempfile
import sys
import types

_EMOMAS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SIDECAR = os.path.dirname(_EMOMAS)
sys.path.insert(0, _EMOMAS)                  # emomas/ on path

logging.getLogger("dataset.seeder").setLevel(logging.ERROR)   # repair counts are asserted below

from dataset import (apply_schema, UnifiedDatasetLoader, CanonicalRow, PSYCH_KEYS, MAPPINGS,
                     compute_utility, HashingEmbedder, cosine, is_duplicate,
                     seed_dataset, seed_all, harvest_winning_path, handle_reward_command,
                     DuplicateHarvest)
from dataset.csv_repair import repair
from dataset.seeder import _bedtime, NA_RATE


class ConstantEmbedder:
    def __call__(self, text): return [1.0] + [0.0] * 127   # everything collides


def _loader():
    conn = sqlite3.connect(":memory:")
    apply_schema(conn, backend="sqlite")
    return UnifiedDatasetLoader(conn, paramstyle="qmark")


def _raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


def test_utility_signs():
    assert compute_utility(100, 80, "lower_is_better") == 0.2
    assert compute_utility(100, 120, "lower_is_better") == -0.2
    assert compute_utility(100, 120, "higher_is_better") == 0.2
    assert compute_utility(0, 5, "higher_is_better") == 0.0
    assert _raises(ValueError, compute_utility, 100, 80, "sideways")
    assert _raises(ValueError, compute_utility, 0, 80, "sideways")   # even at T=0
    print("  utility signs (+ unknown direction rejected)  OK")


def test_utility_parity_with_verifier():
    """Phase-5 contract from utility.py: the pod's and the verifier's formulas agree."""
    sys.path.insert(0, _SIDECAR)
    from verifier.scoring import compute_utility as v_util
    for t in (100.0, 7.0, 0.0, -50.0):
        for a in (0.0, 80.0, 120.0, 7.0):
            for d in ("lower_is_better", "higher_is_better"):
                assert compute_utility(t, a, d) == v_util(t, a, d), (t, a, d)
    assert _raises(ValueError, v_util, 100.0, 80.0, "sideways")
    print("  utility parity with verifier/scoring.py (both reject bad direction)  OK")


def test_csv_repair_units():
    hdr = ["id", "n", "text", "m"]
    ck = {"id": "number", "n": "number", "m": "number"}
    assert repair(["1", "2", "a", "3"], hdr, ck) == (["1", "2", "a", "3"], "clean")
    row, st = repair(["1", "2", "a", " b", "3"], hdr, ck)               # unquoted comma
    assert st == "repaired" and row == ["1", "2", "a, b", "3"], (row, st)
    assert repair(["1", "2", "3"], hdr, ck)[1] == "short"
    assert repair(["1", "x", "a", "3"], hdr, ck)[1] == "unrepairable"   # bad number
    # two text columns, one fragment each could belong to either -> ambiguous unless validated
    hdr2 = ["id", "t1", "t2", "m"]
    assert repair(["1", "a", " b", " c", "3"], hdr2, {"id": "number", "m": "number"})[0] is None
    # documented missing-column fill
    hdr3 = ["id", "t1", "gone", "t2", "m"]
    row, st = repair(["1", "a", " b", "c", " d", "3"], hdr3, {"m": "number"}, missing_col="gone")
    assert st == "repaired_missing_column" and row == ["1", "a, b", "", "c, d", "3"], (row, st)
    assert repair(["1", "a", " b", "c", " d", "3"], hdr3, {"m": "number"})[0] is None   # no fill unless named
    print("  csv repair: clean / repaired / short / ambiguous / missing-column  OK")


def test_seed_from_real_csvs():
    ld = _loader()
    counts = seed_all(ld, embedder=HashingEmbedder(), limit_per=12)
    for name, n in counts.items():
        assert n > 0, f"{name} seeded 0 rows"
    total = ld.count(source_origin="skill_seed")
    assert total == sum(counts.values())
    # every seed is a root, has a direction, and exactly the 4 psych keys
    sample = ld.sample(10, seed=0)
    for r in sample:
        assert r.source_origin != "skill_seed" or r.parent_global_id is None
        assert r.utility_direction in ("lower_is_better", "higher_is_better")
        assert set(r.psychological_fields) == set(PSYCH_KEYS)
    print(f"  seeded from {len(counts)} CSVs: {counts} (total {total})  OK")
    return ld


def test_full_seed_quality():
    ld = _loader()
    stats = {}
    counts = seed_all(ld, embedder=HashingEmbedder(), stats=stats)
    cur = ld.conn.cursor()
    for name, n in counts.items():
        st = stats[name]
        # damaged CSV rows are realigned, not dropped or ingested shifted
        assert n >= 95, (name, n, st)
        cur.execute("SELECT COUNT(*) FROM emomas_master_dataset "
                    "WHERE dataset_id=? AND opponent_demand='N/A'", (name,))
        na = cur.fetchone()[0]
        assert na == round(NA_RATE * n), (name, na, n)           # ~8% exactly, per dataset
        # state_calibration / risk_and_constraints are populated
        cur.execute("SELECT COUNT(*) FROM emomas_master_dataset WHERE dataset_id=? "
                    "AND (state_calibration='{}' OR risk_and_constraints='{}')", (name,))
        assert cur.fetchone()[0] == 0, f"{name}: empty state/risk"
        # no two psych keys read the same source column
        cols = [c for c in MAPPINGS[name]["psych"].values() if isinstance(c, str)]
        assert len(cols) == len(set(cols)), f"{name}: duplicated psych column"
    # different datasets get different N/A placements (per-dataset seed)
    cur.execute("SELECT dataset_id, GROUP_CONCAT(rn) FROM (SELECT dataset_id, "
                "ROW_NUMBER() OVER (PARTITION BY dataset_id ORDER BY created_unix_ms, rowid) rn, "
                "opponent_demand FROM emomas_master_dataset) WHERE opponent_demand='N/A' "
                "GROUP BY dataset_id")
    patterns = {d: p for d, p in cur.fetchall()}
    assert len(set(patterns.values())) > 1, patterns
    # the benchmark CSVs are properly quoted now (scripts/rewrite_benchmark_csvs.py):
    # every row reads clean; only rows without a numeric target are skipped
    for name, st in stats.items():
        assert st["repaired"] == st["repaired_missing_column"] == st["skipped_short"] == 0, (name, st)
        assert st["clean"] + st["skipped_unrepairable"] == 100 and st["skipped_unrepairable"] <= 1, (name, st)
    # bedtime: minutes past 8 PM, monotonic across midnight, same scale as the negotiators
    assert _bedtime("10:30 PM") == 150 and _bedtime("12:30 AM") == 270 and _bedtime("2:00 AM") == 360
    assert _bedtime("8:30 PM") == 30                                  # positive -> O_i sign holds
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from llm.time_parse import bedtime_minutes
    for clock in ("8:45 PM", "10:30 PM", "11:59 PM", "12:30 AM", "3:00 AM"):
        assert _bedtime(clock) == bedtime_minutes(clock), clock
    cur.execute("SELECT MIN(target_value), MAX(target_value), MIN(metric_unit) FROM "
                "emomas_master_dataset WHERE dataset_id='education'")
    lo, hi, unit = cur.fetchone()
    assert unit == "minutes_past_8pm" and 0 < lo <= hi < 24 * 60, (lo, hi, unit)
    print(f"  full seed: {counts}; N/A ~{NA_RATE:.0%} per dataset; state/risk filled; "
          f"CSVs read clean; bedtime = minutes past 8 PM  OK")


def test_backward_harvest(ld):
    # pick a debt seed as the "winning" row
    cur = ld.conn.cursor()
    cur.execute("SELECT global_id FROM emomas_master_dataset "
                "WHERE dataset_id='debt' AND source_origin='skill_seed' LIMIT 1")
    win_id = cur.fetchone()[0]
    before = ld.count()
    res = harvest_winning_path(ld, win_id, embedder=HashingEmbedder(), seed=0)
    after = ld.count()
    assert res["lineage_depth"] == 1, res["lineage_depth"]        # seed is a root
    assert res["lineage"][0] == win_id
    attempted = res["inserted_count"] + res["dropped_duplicates"]
    assert 4 <= attempted <= 7, attempted                         # 1-2 win + 3-5 cf
    assert res["inserted_count"] >= 1                             # dataset grows
    assert after - before == res["inserted_count"]
    # parentage: the primary scenario_win points at the winning row (always kept)
    cur.execute("SELECT COUNT(*) FROM emomas_master_dataset "
                "WHERE source_origin='scenario_win' AND parent_global_id=?", (win_id,))
    assert cur.fetchone()[0] >= 1
    # the verified winning row is flagged
    assert ld.get(win_id).is_winning is True
    # multi-level lineage: harvest a harvested row, then one of its children
    r2 = harvest_winning_path(ld, res["inserted"][0], embedder=HashingEmbedder(), seed=1)
    r3 = harvest_winning_path(ld, r2["inserted"][-1], embedder=HashingEmbedder(), seed=2)
    assert r2["lineage_depth"] == 2 and r3["lineage_depth"] == 3, (r2["lineage"], r3["lineage"])
    assert r3["lineage"][-1] == win_id and r3["epoch"] == 3
    print(f"  backward harvest: lineage_depth=1/2/3 inserted={res['inserted_count']} "
          f"dropped={res['dropped_duplicates']} (attempted={attempted}); winner flagged  OK")


def test_dedup_fires():
    # seed + harvest with an embedder where everything is identical -> all dropped
    conn = sqlite3.connect(":memory:"); apply_schema(conn)
    ld = UnifiedDatasetLoader(conn)
    seed_dataset(ld, "debt", embedder=ConstantEmbedder(), limit=5)
    cur = ld.conn.cursor()
    cur.execute("SELECT global_id FROM emomas_master_dataset LIMIT 1")
    win_id = cur.fetchone()[0]
    res = harvest_winning_path(ld, win_id, embedder=ConstantEmbedder(), seed=0)
    # only the always-kept primary win survives; every gated row collides -> dropped
    assert res["inserted_count"] == 1 and res["dropped_duplicates"] >= 3, res
    # and the unit gate
    e = HashingEmbedder()
    v = e("creditor debtor collateral breakdown")
    assert is_duplicate(v, [v]) is True
    assert is_duplicate(e("wholly different alpha beta gamma"), [v]) is False
    assert abs(cosine(v, v) - 1.0) < 1e-9
    # cosine is scale-free: un-normalised encoder output still dedups correctly
    assert abs(cosine([3.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-9
    assert is_duplicate([5.0, 5.0], [[1.0, 1.0]]) is True
    assert is_duplicate([5.0, 0.0], [[0.0, 2.0]]) is False
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    print(f"  dedup gate: constant-embed harvest inserted={res['inserted_count']} "
          f"(primary win only) dropped={res['dropped_duplicates']}; cosine scale-free  OK")


def test_stratified_sampling(ld):
    # population now has skill_seed + harvested non-seed rows
    total = ld.count()
    n_win = ld.count(source_origin="scenario_win")
    n_cf = ld.count(source_origin="win_counterfactual")
    non_seed_pop = total - ld.count(source_origin="skill_seed")
    assert non_seed_pop > 0 and n_cf > n_win     # counterfactuals outnumber wins in the table
    pop_frac = non_seed_pop / total
    draws, hits, n, wins, cfs = 200, 0, 0, 0, 0
    for s in range(draws):
        samp = ld.sample(5, seed=s)
        n += len(samp)
        hits += sum(1 for r in samp if r.source_origin != "skill_seed")
        wins += sum(1 for r in samp if r.source_origin == "scenario_win")
        cfs += sum(1 for r in samp if r.source_origin == "win_counterfactual")
    samp_frac = hits / n
    assert samp_frac > pop_frac, (samp_frac, pop_frac)   # empirical wins boosted
    win_frac = wins / n
    assert win_frac > n_win / total, (win_frac, n_win / total)
    # synthetic counterfactuals never drown out the empirical wins
    assert cfs <= 1.25 * wins, (cfs, wins)
    # deterministic for a given seed
    a = [r.global_id for r in ld.sample(8, seed=7)]
    b = [r.global_id for r in ld.sample(8, seed=7)]
    assert a == b and len(set(a)) == len(a)
    print(f"  stratified sampling: non-seed {samp_frac:.3f} > pop {pop_frac:.3f}; "
          f"cf draws {cfs} <= 1.25x win draws {wins} (table has cf {n_cf} > win {n_win})  OK")


def test_schema_and_store_contracts():
    ld = _loader(); conn = ld.conn; cur = conn.cursor()
    cols = {r[1]: r[2] for r in cur.execute("PRAGMA table_info(emomas_master_dataset)")}
    assert cols["created_unix_ms"] == "BIGINT" and cols["target_value"] == "DOUBLE PRECISION", cols
    # CHECK constraints catch rows that bypass the dataclass
    bad = ("x:1", "debt", None, "artex_win", 0, "", "", 1.0, "", "", "lower_is_better", "",
           "{}", "{}", "{}", "", "{}", None, 0, 1)
    assert _raises(sqlite3.IntegrityError, cur.execute,
                   f"INSERT INTO emomas_master_dataset VALUES ({','.join('?' * len(bad))})", bad)
    conn.rollback()
    # foreign key: a derived row must point at an existing parent
    orphan = CanonicalRow(dataset_id="debt", source_origin="scenario_win",
                          utility_direction="lower_is_better", parent_global_id="debt:missing")
    assert _raises(sqlite3.IntegrityError, ld.insert, orphan)
    # envelope invariant: seed is a root, derived rows have parents
    assert _raises(ValueError, CanonicalRow, dataset_id="debt", source_origin="skill_seed",
                   utility_direction="lower_is_better", parent_global_id="debt:x")
    assert _raises(ValueError, CanonicalRow, dataset_id="debt", source_origin="scenario_win",
                   utility_direction="lower_is_better")
    # insert_many is all-or-nothing
    a = CanonicalRow(dataset_id="debt", source_origin="skill_seed", utility_direction="lower_is_better")
    dup = CanonicalRow(dataset_id="debt", source_origin="skill_seed",
                       utility_direction="lower_is_better", global_id=a.global_id)
    assert _raises(sqlite3.IntegrityError, ld.insert_many, [a, dup])
    assert ld.count() == 0, "partial insert_many survived"
    # round trip keeps JSON fields and a full-size ms timestamp
    a.created_unix_ms = 1_764_000_000_000
    a.state_calibration = {"x": 1.5}; a.embedding = [0.6, 0.8]
    ld.insert(a)
    back = ld.get(a.global_id)
    assert back.state_calibration == {"x": 1.5} and back.embedding == [0.6, 0.8]
    assert back.created_unix_ms == 1_764_000_000_000
    print("  schema: BIGINT/DOUBLE, CHECKs, FK, root invariant; insert_many atomic; round trip  OK")


def test_jsonb_decoded_values():
    """Postgres JSONB comes back already decoded; readers must accept that."""
    class Cur:
        description = [("embedding",)]
        def execute(self, *a): pass
        def fetchall(self): return [([0.1, 0.2],), ('[0.3, 0.4]',)]
    conn = types.SimpleNamespace(cursor=lambda: Cur())
    embs = UnifiedDatasetLoader(conn, paramstyle="format").all_embeddings()
    assert embs == [[0.1, 0.2], [0.3, 0.4]], embs
    row = CanonicalRow(dataset_id="debt", source_origin="skill_seed",
                       utility_direction="lower_is_better", psychological_fields={"objective_risk": "x"})
    d = dict(zip(__import__("dataset").COLUMNS, row.to_db_tuple()))
    for c in ("state_calibration", "risk_and_constraints", "psychological_fields",
              "domain_payload", "embedding"):
        d[c] = __import__("json").loads(d[c]) if d[c] is not None else None   # as JSONB returns
    assert CanonicalRow.from_db_row(d).psychological_fields["objective_risk"] == "x"
    print("  JSONB already-decoded values accepted by all_embeddings/from_db_row  OK")


def test_postgres_roundtrip():
    dsn = os.environ.get("EMOMAS_TEST_PG_DSN")
    if not dsn:
        print("  postgres round trip: SKIPPED (set EMOMAS_TEST_PG_DSN to run)")
        return
    try:
        import psycopg as pg
    except ImportError:
        import psycopg2 as pg
    conn = pg.connect(dsn)
    try:
        cur = conn.cursor()
        cur.execute("DROP TABLE IF EXISTS emomas_umbrella_tick, emomas_umbrella_episode, "
                    "emomas_harvest_log, emomas_master_dataset")
        conn.commit()
        apply_schema(conn, backend="postgres")
        ld = UnifiedDatasetLoader(conn, paramstyle="format")
        seed_dataset(ld, "debt", limit=6)
        cur.execute("SELECT global_id FROM emomas_master_dataset LIMIT 1")
        win = cur.fetchone()[0]
        res = harvest_winning_path(ld, win, seed=0, objective_id="pg-1")
        assert res["inserted_count"] >= 1 and ld.get(win).is_winning
        n = ld.count()
        assert _raises(DuplicateHarvest, harvest_winning_path, ld, win, seed=1, objective_id="pg-1")
        assert ld.count() == n                      # duplicate rolled back, nothing added
        assert len(ld.sample(4, seed=0)) == 4
        cur.execute("DROP TABLE emomas_umbrella_tick, emomas_umbrella_episode, "
                    "emomas_harvest_log, emomas_master_dataset"); conn.commit()
    finally:
        conn.close()
    print("  postgres round trip: schema + seed + harvest (idempotent) + sample  OK")


def test_verifier_harvest_wiring():
    """The verifier's harvest flag drives the node's own harvester, owner only."""
    sys.path.insert(0, _SIDECAR)
    from verifier import Objective, Outcome, ObjectiveVerifier

    loaders = {n: _loader() for n in ("node_a", "node_b", "node_c")}
    for ld in loaders.values():
        seed_dataset(ld, "debt", limit=5)
    results = {n: [] for n in loaders}
    sinks = {n: (lambda cmd, _n=n: results[_n].append(
        handle_reward_command(cmd, loaders[_n], _n, seed=0))) for n in loaders}
    v = ObjectiveVerifier(dispatch=sinks)

    cur = loaders["node_a"].conn.cursor()
    cur.execute("SELECT global_id FROM emomas_master_dataset LIMIT 1")
    win = cur.fetchone()[0]
    before = {n: ld.count() for n, ld in loaders.items()}
    v.add_objective(Objective("a1", "node_a", "anchoring", "debt", 0, 100.0, "lower_is_better"))
    v.add_objective(Objective("a2", "node_a", "anchoring", "debt", 1, 100.0, "lower_is_better"))
    v.add_objective(Objective("a3", "node_a", "anchoring", "debt", 2, 100.0, "lower_is_better"))
    v.pull("node_a")
    v.complete("node_a", Outcome("a1", "node_a", True, 70.0, 0.1, winning_scenario_id=win))
    assert results["node_a"][-1]["harvested"] is True
    assert loaders["node_a"].count() > before["node_a"]
    # the same command delivered again (retry / duplicate) does not harvest twice
    after_first = loaders["node_a"].count()
    again = types.SimpleNamespace(node_id="node_a", objective_id="a1", harvest=True,
                                  winning_scenario_id=win)
    dup = handle_reward_command(again, loaders["node_a"], "node_a", seed=5)
    assert dup["harvested"] is False and "already harvested" in dup["reason"], dup
    assert loaders["node_a"].count() == after_first
    # ... even when the pre-check is bypassed (two deliveries racing)
    assert _raises(DuplicateHarvest, harvest_winning_path, loaders["node_a"], win,
                   seed=6, objective_id="a1")
    assert loaders["node_a"].count() == after_first
    assert loaders["node_b"].count() == before["node_b"] and results["node_b"] == []
    assert loaders["node_c"].count() == before["node_c"] and results["node_c"] == []
    # walk-away -> no harvest; win without a row id -> no harvest flag at all
    v.pull("node_a")
    v.complete("node_a", Outcome("a2", "node_a", False, 0.0, 0.0, winning_scenario_id=win))
    assert results["node_a"][-1]["harvested"] is False
    v.pull("node_a")
    cmd = v.complete("node_a", Outcome("a3", "node_a", True, 70.0, 0.0))
    assert cmd.harvest is False and results["node_a"][-1]["harvested"] is False
    # a row id from another node's dataset is not harvested here
    other = types.SimpleNamespace(node_id="node_a", objective_id="x", harvest=True,
                                  winning_scenario_id="debt:not-here")
    assert handle_reward_command(other, loaders["node_a"], "node_a")["harvested"] is False
    # a misrouted command is refused outright
    assert _raises(PermissionError, handle_reward_command, other, loaders["node_b"], "node_b")
    # non-finite outcomes are rejected before they can score
    assert _raises(ValueError, Outcome, "a9", "node_a", True, float("nan"), 0.0)
    assert _raises(ValueError, Outcome, "a9", "node_a", True, 70.0, 1.5)
    print("  verifier harvest flag -> owning node's harvester only; idempotent; skips + guards  OK")


def test_everyday_domains_replay():
    """Everyday domains: optional seeding, and recorded outcomes become wins only
    through the verifier (agreement AND reward > 0), idempotently."""
    sys.path.insert(0, _SIDECAR)
    from dataset import EVERYDAY_DOMAINS, recorded_outcomes
    from verifier.replay import replay
    from verifier.scoring import compute_utility as v_util
    samples = os.path.join(_SIDECAR, "proposals", "everyday_domains")

    # a data dir without the domain files -> seed_all skips them without error
    from dataset.seeder import _DATA_DIR
    tmp = tempfile.mkdtemp()
    try:
        for m in MAPPINGS.values():
            if not m.get("optional"):
                shutil.copy(os.path.join(_DATA_DIR, m["file"]), tmp)
        counts0 = seed_all(_loader(), data_dir=tmp, limit_per=2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert not set(EVERYDAY_DOMAINS) & set(counts0), counts0
    assert set(counts0) == {n for n, m in MAPPINGS.items() if not m.get("optional")}

    from verifier.scoring import NEAR_MISS_BAND

    def _nm(target, agreed, agreement, direction):
        # mirror verifier.classify_near_miss: not a win, |clip(O_i)| <= band
        a = agreed if agreement else 0.0
        o = v_util(target, a, direction)
        win = agreement and o > 0
        return (not win) and abs(max(-1.0, min(1.0, o))) <= NEAR_MISS_BAND

    ld = _loader()
    node = "node_a"
    expected_wins, expected_nm = {}, {}
    for ds in EVERYDAY_DOMAINS:
        n = seed_dataset(ld, ds, data_dir=samples)
        assert n == 5, (ds, n)
        row = ld.get(next(iter(ld.seed_ids_by_payload(ds, "Case_ID").values())))
        assert row.utility_direction == MAPPINGS[ds]["utility_direction"]
        assert row.metric_unit == MAPPINGS[ds]["metric_unit"]
        recs = recorded_outcomes(ds, samples)
        assert len(recs) == 5
        expected_wins[ds] = sum(1 for r in recs if r["agreement"] and
                                v_util(r["target"], r["agreed_value"], r["direction"]) > 0)
        expected_nm[ds] = sum(1 for r in recs if
                              _nm(r["target"], r["agreed_value"], r["agreement"], r["direction"]))
    assert MAPPINGS["freelance_rate"]["utility_direction"] == "higher_is_better"
    assert expected_wins == {"freelance_rate": 2, "appointment_booking": 2,
                             "tax_payment_plan": 1}, expected_wins
    # a win and a near-miss are mutually exclusive, so they never double-count a row
    for ds in EVERYDAY_DOMAINS:
        assert expected_wins[ds] + expected_nm[ds] <= 5, (ds, expected_wins, expected_nm)
    assert sum(expected_nm.values()) > 0, expected_nm   # the sample set has near-misses

    sink = lambda cmd: handle_reward_command(cmd, ld, node, seed=0)  # noqa: E731
    before = ld.count(source_origin="scenario_win")
    before_nm = ld.count(source_origin="scenario_near_miss")
    for ds in EVERYDAY_DOMAINS:
        c = replay(node, ds, recorded_outcomes(ds, samples),
                   ld.seed_ids_by_payload(ds, "Case_ID"), sink)
        assert c["replayed"] == 5 and c["missing_scenario"] == 0, c
        assert c["harvest_flagged"] == expected_wins[ds] == c["harvested"], (ds, c)
        assert c["near_miss_flagged"] == expected_nm[ds] == c["near_miss_harvested"], (ds, c)
    # exactly the winning seeds are flagged; walk-aways / below-target are not.
    # near-miss harvesting never flags a seed as winning.
    cur = ld.conn.cursor()
    cur.execute("SELECT COUNT(*) FROM emomas_master_dataset WHERE is_winning = 1 "
                "AND source_origin = 'skill_seed'")
    assert cur.fetchone()[0] == 5
    after = ld.count()
    assert ld.count(source_origin="scenario_win") > before
    assert ld.count(source_origin="scenario_near_miss") > before_nm   # near-misses mined too
    # second replay: nothing new; wins AND near-misses are already harvested
    for ds in EVERYDAY_DOMAINS:
        c = replay(node, ds, recorded_outcomes(ds, samples),
                   ld.seed_ids_by_payload(ds, "Case_ID"), sink)
        assert c["harvested"] == 0 and c["near_miss_harvested"] == 0, c
        assert c["already_harvested"] == expected_wins[ds] + expected_nm[ds], (ds, c)
    assert ld.count() == after

    # the generated 100-row files: every row seeded, labeled synthetic, and the
    # replay harvests exactly the rows the verifier scores as wins
    full = _loader()
    harvested = {}
    for ds in EVERYDAY_DOMAINS:
        if not os.path.exists(os.path.join(_DATA_DIR, MAPPINGS[ds]["file"])):
            continue
        assert seed_dataset(full, ds) == 100
        ids = full.seed_ids_by_payload(ds, "Case_ID")
        assert full.get(ids["1"]).domain_payload.get("Data_Origin", "").startswith("synthetic_template_v")
        recs = recorded_outcomes(ds)
        want = sum(1 for r in recs if r["agreement"] and
                   v_util(r["target"], r["agreed_value"], r["direction"]) > 0)
        c = replay(node, ds, recs, ids, lambda cmd: handle_reward_command(cmd, full, node, seed=0))
        assert c["replayed"] == 100 and c["harvested"] == want == c["harvest_flagged"], (ds, c)
        harvested[ds] = c["harvested"]
    print(f"  everyday domains: optional seed; samples replay verified wins + near-misses, "
          f"idempotent; generated files harvested {harvested}  OK")


def test_near_miss_harvest():
    """Failure-mode mining: a near-miss harvest grows the negative side of the
    dataset without ever flagging a winner, and stays idempotent per objective."""
    from dataset import harvest_near_miss_path, SOURCE_ORIGINS
    assert "scenario_near_miss" in SOURCE_ORIGINS and "near_miss_counterfactual" in SOURCE_ORIGINS
    ld = _loader()
    seed_dataset(ld, "debt", limit=5)
    cur = ld.conn.cursor()
    cur.execute("SELECT global_id FROM emomas_master_dataset "
                "WHERE dataset_id='debt' AND source_origin='skill_seed' LIMIT 1")
    nm_id = cur.fetchone()[0]
    before = ld.count()
    res = harvest_near_miss_path(ld, nm_id, embedder=HashingEmbedder(), seed=0,
                                 objective_id="obj-nm-1")
    after = ld.count()
    assert res["lineage_depth"] == 1 and res["lineage"][0] == nm_id
    assert res["inserted_count"] >= 1 and after - before == res["inserted_count"]
    attempted = res["inserted_count"] + res["dropped_duplicates"]
    assert 3 <= attempted <= 5, attempted                         # 1 primary + 2-4 cf
    # the harvested-from row is NOT flagged winning (a near-miss is a hard negative)
    assert ld.get(nm_id).is_winning is False
    n_nm = ld.count(source_origin="scenario_near_miss")
    n_nmcf = ld.count(source_origin="near_miss_counterfactual")
    assert n_nm >= 1 and n_nmcf >= 1
    # every harvested near-miss row has is_winning = 0
    cur.execute("SELECT COUNT(*) FROM emomas_master_dataset WHERE is_winning = 1 "
                "AND source_origin IN ('scenario_near_miss','near_miss_counterfactual')")
    assert cur.fetchone()[0] == 0
    # parentage: the primary near-miss points at the harvested-from row
    cur.execute("SELECT COUNT(*) FROM emomas_master_dataset "
                "WHERE source_origin='scenario_near_miss' AND parent_global_id=?", (nm_id,))
    assert cur.fetchone()[0] == 1
    # idempotent per objective: a duplicate delivery hits the harvest log
    assert _raises(DuplicateHarvest, harvest_near_miss_path, ld, nm_id,
                   seed=1, objective_id="obj-nm-1")
    assert ld.count() == after
    print(f"  near-miss harvest: inserted={res['inserted_count']} (no winner flagged); "
          f"table nm={n_nm} nmcf={n_nmcf}; idempotent per objective  OK")


def test_near_miss_sampling_cap():
    """near_miss_counterfactual draws are capped by scenario_near_miss, exactly
    as win_counterfactual is capped by scenario_win: synthetic variations never
    outnumber the empirical rows they came from."""
    from dataset import harvest_near_miss_path, harvest_winning_path
    ld = _loader()
    seed_dataset(ld, "debt", limit=6)
    cur = ld.conn.cursor()
    cur.execute("SELECT global_id FROM emomas_master_dataset "
                "WHERE source_origin='skill_seed' ORDER BY global_id")
    seeds = [r[0] for r in cur.fetchall()]
    harvest_winning_path(ld, seeds[0], seed=0, objective_id="w1")
    harvest_near_miss_path(ld, seeds[1], seed=0, objective_id="n1")
    harvest_near_miss_path(ld, seeds[2], seed=1, objective_id="n2")
    n_nm = ld.count(source_origin="scenario_near_miss")
    n_nmcf = ld.count(source_origin="near_miss_counterfactual")
    assert n_nm >= 1 and n_nmcf >= 1
    nmcf_draws = nm_draws = n = 0
    for s in range(200):
        samp = ld.sample(5, seed=s)
        n += len(samp)
        nm_draws += sum(1 for r in samp if r.source_origin == "scenario_near_miss")
        nmcf_draws += sum(1 for r in samp if r.source_origin == "near_miss_counterfactual")
    assert nm_draws > 0
    # synthetic near-miss variations never drown out the empirical near-misses
    assert nmcf_draws <= 1.25 * nm_draws, (nmcf_draws, nm_draws)
    print(f"  near-miss sampling: nmcf draws {nmcf_draws} <= 1.25x nm draws {nm_draws} "
          f"(table nm={n_nm} nmcf={n_nmcf})  OK")


def test_curriculum_tiers():
    """Step-driven tier curriculum over the card `tier` field (no laps). Wins and
    near-misses push up; stalls push down; hysteresis prevents thrashing."""
    from dataset import CurriculumScheduler, result_from_command, MIN_TIER, MAX_TIER, TIERS

    s = CurriculumScheduler(window=4, promote_threshold=0.75, demote_threshold=0.25)
    assert s.tier == MIN_TIER == 1 and s.select_tier() == 1
    # a partial (sub-window) run does not move the tier
    s.record("win"); s.record("win")
    assert s.tier == 1
    # a full window of wins promotes exactly once, then the window is cleared
    s.record("win"); s.record("win")
    assert s.tier == 2 and s.mean_credit() == 0.0
    # near-misses are partial credit: a window of near-misses (mean 0.5) sits in
    # the dead band and does NOT promote or demote
    for _ in range(4):
        s.record("near_miss")
    assert s.tier == 2, s.tier
    # a strong run (3 wins + 1 near-miss -> 0.875) promotes to the top tier
    s.record("win"); s.record("win"); s.record("win"); s.record("near_miss")
    assert s.tier == MAX_TIER == 3
    # cannot promote past the hardest tier
    for _ in range(4):
        s.record("win")
    assert s.tier == 3
    # a window of failures demotes, one tier at a time, never below the easiest
    d = CurriculumScheduler(tier=3, window=4)
    for _ in range(4):
        d.record("fail")
    assert d.tier == 2
    for _ in range(4):
        d.record("fail")
    assert d.tier == 1
    for _ in range(4):
        d.record("fail")
    assert d.tier == MIN_TIER == 1

    # classify a verifier command into the curriculum signal
    assert result_from_command(types.SimpleNamespace(harvest=True, near_miss=False)) == "win"
    assert result_from_command(types.SimpleNamespace(harvest=False, near_miss=True)) == "near_miss"
    assert result_from_command(types.SimpleNamespace(harvest=False, near_miss=False)) == "fail"
    e = CurriculumScheduler(window=4)
    for _ in range(4):
        e.record_command(types.SimpleNamespace(harvest=True, near_miss=False))
    assert e.tier == 2

    # round-trips through its JSON state (a pod persists this in its mem_bank)
    r = CurriculumScheduler.from_dict(e.to_dict())
    assert r.to_dict() == e.to_dict() and r.tier == e.tier
    # guards
    assert _raises(ValueError, CurriculumScheduler, 0)                       # bad tier
    assert _raises(ValueError, CurriculumScheduler, 1, 0)                    # window < 1
    assert _raises(ValueError, lambda **k: CurriculumScheduler(**k),         # demote >= promote
                   promote_threshold=0.3, demote_threshold=0.3)
    assert _raises(ValueError, e.record, "banana")                          # bad result
    print(f"  curriculum tiers {TIERS}: step-driven promote/demote, hysteresis, "
          f"near-miss partial credit, JSON round-trip  OK")


def main():
    test_utility_signs()
    test_utility_parity_with_verifier()
    test_csv_repair_units()
    ld = test_seed_from_real_csvs()
    test_full_seed_quality()
    test_backward_harvest(ld)
    test_dedup_fires()
    test_stratified_sampling(ld)
    test_schema_and_store_contracts()
    test_jsonb_decoded_values()
    test_postgres_roundtrip()
    test_verifier_harvest_wiring()
    test_near_miss_harvest()
    test_near_miss_sampling_cap()
    test_curriculum_tiers()
    test_everyday_domains_replay()
    print("PHASE 4 OK: envelope + loader + CSV seeder + backward harvester + dedup + sampling "
          "+ verifier wiring + near-miss mining + curriculum tiers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
