"""
Umbrella & Guardrails protocol checks. Run from the repo root:
    python emomas/dataset/selftest_umbrella.py

In-memory SQLite, no models. Covers each of the five stages against its formula,
then the dataset generator: storage, idempotency, the join back to the master
dataset, and the JSONL export (versioned, numbers and move names only).
"""

import json
import logging
import math
import os
import random
import sqlite3
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # emomas/
logging.disable(logging.CRITICAL)

from dataset import (apply_schema, UnifiedDatasetLoader, seed_all, CanonicalRow,
                     generate_umbrella_traces, export_umbrella_jsonl, iter_export_records,
                     EXPORT_SCHEMA, PROTOCOL_VERSION)
from dataset.umbrella import (MOVES, MOVE_INDEX, SAFE_MOVE, ShockAbsorber, Worker, ProtocolParams,
                              aligned_utility, beta_kl, masked_prior, run_episode,
                              umbrella_review, _digamma)
from dataset.umbrella_store import scenario_difficulty


def _raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


def test_masked_prior():
    p = masked_prior([0.1, 0.2, 0.3, 0.4], [True, False, True, False])
    assert p[1] == 0.0 and p[3] == 0.0
    assert abs(p[0] - 0.25) < 1e-12 and abs(p[2] - 0.75) < 1e-12
    assert abs(sum(p) - 1.0) < 1e-12
    assert _raises(ValueError, masked_prior, [0.5, 0.5], [False, False])
    assert _raises(ValueError, masked_prior, [1.0], [True, True])
    print("  1. truncated prior: zero outside C_i, renormalised inside, empty C_i refused  OK")


def test_shock_absorber():
    sa = ShockAbsorber(psi=0.5, sigma=0.15, delta=0.3, tau_shift=6.0)
    # ln BF matches the two-hypothesis formula by hand
    y = 0.62
    def n(x, m): return math.exp(-(x - m) ** 2 / (2 * 0.15 ** 2))
    want = math.log(0.5 * n(y, 0.8) + 0.5 * n(y, 0.2)) - math.log(n(y, 0.5))
    assert abs(sa.log_bf(y) - want) < 1e-9
    # pure noise around psi: absorbed, never forwarded
    rng = random.Random(0)
    fired = sum(sa.observe(0.5 + rng.gauss(0, 0.15))["shifted"] for _ in range(200))
    assert fired == 0 and sa.psi == 0.5
    # L_t never negative
    assert sa.L >= 0.0
    # a real move to 0.9: fires within a few ticks, resets L, broadcasts psi near 0.9
    fired_at = None
    for tick in range(30):
        r = sa.observe(0.9 + rng.gauss(0, 0.05))
        if r["shifted"]:
            fired_at = tick
            break
    assert fired_at is not None and fired_at < 10, fired_at
    assert sa.L == 0.0 and abs(sa.psi - 0.9) < 0.15 and abs(r["delta_psi"]) > 0.2
    print(f"  2. shock absorber: ln BF formula, 200 noise ticks absorbed, real shift fired at "
          f"tick {fired_at} and reset L  OK")


def test_thompson_and_guardrails():
    rng = random.Random(0)
    w = Worker(index=0, budget=1.0, deadline=5, allowed=[not m.coercive for m in MOVES])
    for t in range(40):
        c = w.choose(rng, psi=0.5, tick=t, lam=0.4, gamma=0.1)
        a = c["action"]
        assert c["mask"][a], "chose a masked move"
        assert not MOVES[a].coercive, "coercive move got through"
        assert MOVES[a].cost <= w.budget - w.spent + 1e-9, "over budget"
        if t >= w.deadline:
            assert MOVES[a].cost == 0, "concession after the deadline"
        assert all(p == 0 for p, m in zip(c["p_valid"], c["mask"]) if not m)
        # chosen move maximises the aligned utility under the sampled theta
        best = max(u for u in c["utilities"] if u is not None)
        assert c["utilities"][a] == best
        w.observe(a, rng.random() < 0.5, t, tau_esc=99.0)
        if w.done:
            break
    # utility formula
    m = MOVES[MOVE_INDEX["package_trade"]]
    u = aligned_utility(m, theta=0.6, psi=0.3, lam=0.4, gamma=0.1)
    want = 0.6 * 0.6 * m.step + 0.4 * (0.3 * m.speed + 0.7 * m.value) - 0.1 * m.cost
    assert abs(u - want) < 1e-12
    print("  3. Thompson choice: always inside C_i (no coercion, within B_i, clock), "
          "argmax of U_i; utility formula  OK")


def test_surprisal_and_blameless_update():
    w = Worker(index=0, budget=5.0, deadline=50, allowed=[True] * len(MOVES))
    a = MOVE_INDEX["reframe"]
    w.alpha[a], w.beta[a] = 8.0, 2.0                    # predictive P(success) = 0.8
    obs = w.observe(a, 0, tick=0, tau_esc=1.5)          # a failure: S = -ln 0.2
    assert abs(obs["surprisal"] + math.log(0.2)) < 1e-12
    assert obs["escalate"]                              # 1.609 >= 1.5
    assert w.alpha[a] == 8.0 and w.beta[a] == 3.0      # plain Bayes, no extra penalty
    obs2 = w.observe(a, 1, tick=1, tau_esc=1.5)         # success: S = -ln(8/11)
    assert abs(obs2["surprisal"] + math.log(8 / 11)) < 1e-12 and not obs2["escalate"]
    print("  4. surprisal = -ln P(o|a,D) before the update; escalation at tau_esc; "
          "blameless Beta update  OK")


def test_kl_and_tightening():
    # digamma spot values and KL against numerical integration
    assert abs(_digamma(1.0) + 0.5772156649015329) < 1e-10
    assert abs(_digamma(0.5) - (-0.5772156649015329 - 2 * math.log(2))) < 1e-10
    def num_kl(a1, b1, a0, b0, n=20000):
        lb1 = math.lgamma(a1) + math.lgamma(b1) - math.lgamma(a1 + b1)
        lb0 = math.lgamma(a0) + math.lgamma(b0) - math.lgamma(a0 + b0)
        s = 0.0
        for i in range(1, n):
            x = i / n
            lp = (a1 - 1) * math.log(x) + (b1 - 1) * math.log(1 - x) - lb1
            lq = (a0 - 1) * math.log(x) + (b0 - 1) * math.log(1 - x) - lb0
            s += math.exp(lp) * (lp - lq) / n
        return s
    for args in [(3, 2, 2, 2), (2, 5, 2, 4), (10, 3, 9, 3)]:
        assert abs(beta_kl(*args) - num_kl(*args)) < 1e-3, args
    assert beta_kl(2, 3, 2, 3) == 0.0 or abs(beta_kl(2, 3, 2, 3)) < 1e-12

    w = Worker(index=0, budget=5.0, deadline=50, allowed=[True] * len(MOVES))
    w.spent = 1.0
    a = MOVE_INDEX["large_concession"]
    w.alpha[a], w.beta[a] = 1.0, 6.0                    # posterior mean 0.14 < 0.25
    assert umbrella_review(w, a, kl=0.01, tau_drift=0.15) is None   # below drift bound
    t = umbrella_review(w, a, kl=0.5, tau_drift=0.15)
    assert t["masked_move"] == "large_concession" and not w.allowed[a]
    assert abs(w.budget - (1.0 + 4.0 * 0.8)) < 1e-12   # remaining room shrunk, spent kept
    # the safe move is never masked, so C_i never empties
    s = MOVE_INDEX[SAFE_MOVE]
    w.alpha[s], w.beta[s] = 1.0, 50.0
    t2 = umbrella_review(w, s, kl=9.0, tau_drift=0.15)
    assert t2["masked_move"] is None and w.allowed[s]
    print("  5. KL(Beta‖Beta) closed form = numeric; tighten C_i only at KL >= tau_drift; "
          "safe move never masked  OK")


def test_episode_determinism_and_invariants():
    sc = [{"global_id": f"x{i}", "difficulty": 0.3 * i} for i in range(3)]
    r1 = run_episode(sc, seed=11)
    r2 = run_episode(sc, seed=11)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    assert len(r1["umbrella"]) == ProtocolParams().n_ticks
    for log in r1["workers"]:
        for s in log:
            a = MOVE_INDEX[s["action"]]
            assert s["mask"][a] and not MOVES[a].coercive
            assert s["spent_after"] <= s["budget_before"] + 1e-9
            assert 0.0 <= s["gap_after"] <= s["gap_before"] <= 1.0
    # across many seeded runs the shock absorber rarely false-alarms and finds real shifts
    fa = hits = total = 0
    for s in range(150):
        r = run_episode([{"global_id": f"s{s}_{i}", "difficulty": 0.5} for i in range(3)], s)
        st = r["summary"]["true_shift_tick"]
        fired = [u["tick"] for u in r["umbrella"] if u["shifted"]]
        if st is None:
            fa += len(fired)
        else:
            total += 1
            fa += len([t for t in fired if t < st])
            hits += any(t >= st for t in fired)
    assert fa <= 3, fa
    assert hits / total >= 0.9, hits / total
    print(f"  episode: deterministic per seed; invariants hold every tick; "
          f"{fa} false alarms in 150 runs, {hits}/{total} real shifts detected  OK")


def _loader():
    conn = sqlite3.connect(":memory:")
    apply_schema(conn, backend="sqlite")
    return UnifiedDatasetLoader(conn, paramstyle="qmark")


def test_generator_store_and_export():
    ld = _loader()
    seed_all(ld, seed=0)
    n_rows = ld.count()
    g = generate_umbrella_traces(ld, episodes=8, n_workers=3, seed=5)
    assert g["stored"] == 8 and g["skipped"] == 0 and g["tick_rows"] > 8 * 24
    again = generate_umbrella_traces(ld, episodes=8, n_workers=3, seed=5)
    assert again == {"stored": 0, "skipped": 8, "tick_rows": 0}
    assert ld.count() == n_rows, "the master dataset itself must not change"
    cur = ld.conn.cursor()
    # every worker tick joins back to a real master-dataset row
    cur.execute("SELECT COUNT(*) FROM emomas_umbrella_tick t LEFT JOIN emomas_master_dataset m "
                "ON t.scenario_global_id = m.global_id WHERE t.worker >= 0 AND m.global_id IS NULL")
    assert cur.fetchone()[0] == 0
    cur.execute("SELECT COUNT(*) FROM emomas_umbrella_tick WHERE worker = -1")
    assert cur.fetchone()[0] == 8 * ProtocolParams().n_ticks
    # the CHECK keeps the umbrella row move-less and worker rows with a move
    assert _raises(sqlite3.IntegrityError, cur.execute,
                   "INSERT INTO emomas_umbrella_tick (episode_id, tick, worker, action, state) "
                   "SELECT episode_id, 999, -1, 'hold', '{}' FROM emomas_umbrella_episode LIMIT 1")
    ld.conn.rollback()
    # a scenario id that is not in the master dataset is refused by the FK
    assert _raises(sqlite3.IntegrityError, cur.execute,
                   "INSERT INTO emomas_umbrella_tick (episode_id, tick, worker, scenario_global_id, "
                   "action, state) SELECT episode_id, 999, 0, 'nope', 'hold', '{}' "
                   "FROM emomas_umbrella_episode LIMIT 1")
    ld.conn.rollback()

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "umbrella.jsonl")
        assert export_umbrella_jsonl(ld, p) == 8
        recs = [json.loads(line) for line in open(p, encoding="utf-8")]
    rec = recs[0]
    assert rec["schema"] == EXPORT_SCHEMA and rec["protocol_version"] == PROTOCOL_VERSION
    assert len(rec["umbrella"]) == ProtocolParams().n_ticks and len(rec["workers"]) == 3
    assert {"dataset_id", "utility_direction", "metric_unit", "ticks"} <= set(rec["workers"][0])
    # numbers and move names only: no scenario prose leaks into the export
    text_cols = ("negotiator_role", "opponent_role", "constant_anchor", "tension_archetype",
                 "psychological_fields", "domain_payload")
    blob = json.dumps(recs)
    for col in text_cols:
        assert f'"{col}"' not in blob, col
    cur.execute("SELECT tension_archetype FROM emomas_master_dataset "
                "WHERE length(tension_archetype) > 8 LIMIT 20")
    for (arch,) in cur.fetchall():
        assert arch not in blob, arch
    assert list(iter_export_records(ld))[0]["episode_id"] == rec["episode_id"]
    print(f"  generator: 8 episodes over the seeded dataset, re-run skipped, master dataset "
          f"untouched, FK + CHECK enforced, JSONL export {EXPORT_SCHEMA} has no scenario text  OK")


def test_difficulty():
    assert scenario_difficulty(10, "N/A") == 0.5
    assert scenario_difficulty(10, 10) == 0.0
    assert scenario_difficulty(10, 15) == 0.5
    assert scenario_difficulty(10, 100) == 1.0
    assert scenario_difficulty(0, 5) == 0.5
    assert scenario_difficulty(None, 5) == 0.5
    print("  scenario difficulty from target vs opponent demand  OK")


def test_postgres_roundtrip():
    dsn = os.environ.get("EMOMAS_TEST_PG_DSN")
    if not dsn:
        print("  postgres round-trip  SKIPPED (set EMOMAS_TEST_PG_DSN)")
        return
    import psycopg
    conn = psycopg.connect(dsn)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS emomas_umbrella_tick, emomas_umbrella_episode, "
                "emomas_harvest_log, emomas_master_dataset CASCADE")
    conn.commit()
    apply_schema(conn, backend="postgres")
    ld = UnifiedDatasetLoader(conn, paramstyle="format")
    for i in range(4):
        ld.insert(CanonicalRow(dataset_id="debt", source_origin="skill_seed",
                               utility_direction="lower_is_better", target_value=10 + i,
                               opponent_demand=str(15 + i)))
    g = generate_umbrella_traces(ld, episodes=2, n_workers=3, seed=1)
    assert g["stored"] == 2
    assert len(list(iter_export_records(ld))) == 2
    cur.execute("DROP TABLE emomas_umbrella_tick, emomas_umbrella_episode, "
                "emomas_harvest_log, emomas_master_dataset")
    conn.commit()
    conn.close()
    print("  postgres round-trip (JSONB)  OK")


def main():
    test_masked_prior()
    test_shock_absorber()
    test_thompson_and_guardrails()
    test_surprisal_and_blameless_update()
    test_kl_and_tightening()
    test_episode_determinism_and_invariants()
    test_difficulty()
    test_generator_store_and_export()
    test_postgres_roundtrip()
    print("UMBRELLA OK: guardrail masks, shock absorber, Thompson sampling, surprisal escalation, "
          "aligned utility, blameless update + drift tightening, dataset generator + export.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
