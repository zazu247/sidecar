"""
Learning-upgrade checks (q_state.LearningConfig). Run from the repo root:
    python emomas/models/selftest_learning.py

Every upgrade is OFF by default, and the paper's maths must be untouched then:
  1. defaults: config is the paper's, env unset -> paper, 392 small/large keys,
     single table, same random stream, terminal-only TD (bit-for-bit vs a
     reference), per-turn manipulation passed in but ignored
  2. config: env parsing, bad values refused
  3. step reward ON: potentials, sign of gap closing / widening, manipulation
     penalty, policy invariance of the gap term (Q' = Q - w*Phi), end to end
  4. double Q ON: one table per update, both converge, less maximisation bias
  5. 4 gap tiers ON: tier rules, 784 states, model keys, orchestrator key unchanged
  6. persistence: Q_B and the config saved; a 2-tier table is not loaded into 4 tiers
No LLM, server or GPU is used.
"""

import os
import random
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EMOMAS = os.path.dirname(HERE)
ROOT = os.path.dirname(EMOMAS)
sys.path.insert(0, EMOMAS)
for k in [k for k in os.environ if k.startswith("EMOMAS_")]:
    del os.environ[k]                          # the defaults below must be the true defaults

from models import q_state as qs  # noqa: E402
from models.bayesian_multiagent import BayesianTransitionModel  # noqa: E402

PAPER = qs.LearningConfig()


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _reference_td(q0, steps, reward, alpha=qs.ALPHA, gamma=qs.GAMMA):
    """The paper's terminal-only backward TD(0), written out independently."""
    q = {k: v.copy() for k, v in q0.items()}
    for t in range(len(steps) - 1, -1, -1):
        key, act = steps[t]
        a = qs.EMOTION_TO_IDX[act]
        target = reward if t == len(steps) - 1 else gamma * float(np.max(q[steps[t + 1][0]]))
        q[key][a] += alpha * (target - q[key][a])
    return q


def _seed(n):
    np.random.seed(n)
    random.seed(n)


def _play(model, gaps, known=None, target=30.0, debtor=("N", "N", "N", "N")):
    known = known or [True] * len(gaps)
    out = []
    for r, (g, k, d) in enumerate(zip(gaps, known, debtor), start=1):
        out.append(model.select_emotion({
            "round": r, "debtor_emotion": d, "current_emotion": model.current_emotion,
            "gap_size": g, "gap_known": k, "target_value": target,
            "gap_large": g > 0.25 * target}))
    return out


# ---------------------------------------------------------------- 1
def t_defaults_are_paper():
    check(PAPER.is_paper and PAPER.n_states == 392, "default config is the paper's")
    check(qs.LearningConfig.from_env({}).is_paper, "no env -> paper")
    check(qs.LearningConfig.from_env({"EMOMAS_STEP_REWARD": "", "EMOMAS_GAP_TIERS": ""}).is_paper,
          "empty env values -> paper")
    m = BayesianTransitionModel()
    check(m.learning.is_paper and not m.online_rl_agent.table.double, "model default: paper, one table")
    outs = _play(m, [40.0, 20.0, 5.0, 2.0])
    check(all(o["rl_state_key"].rsplit("|", 1)[1] in qs.GAPS for o in outs), "small/large keys only")

    # same random stream as before the change: N(0, 0.01) init from default_rng(seed)
    t = qs.TabularQ(seed=7)
    ref = np.random.default_rng(7).normal(0.0, qs.Q_INIT_STD, 7)
    check(np.array_equal(t.values("N|N|early|small"), ref), "single table init unchanged")
    check(t.q_b == {}, "no Q_B when double is off")

    # terminal-only TD, bit for bit against the reference; step_rewards=None and
    # all-zero step rewards both give it
    steps = [("N|N|early|small", "J"), ("J|A|middle|large", "N"), ("N|F|crisis|large", "S")]
    for sr in (None, [0.0, 0.0, 0.0]):
        t = qs.TabularQ(seed=3)
        q0 = {k: t.values(k).copy() for k, _ in steps}
        t.learn_episode(steps, 1.4, sr)
        ref = _reference_td(q0, steps, 1.4)
        check(all(np.array_equal(t.q[k], ref[k]) for k, _ in steps), f"paper TD unchanged (sr={sr})")

    # per-turn manipulation is passed by character matches but ignored when off
    qa = []
    for manip in (None, [0.9, 0.9, 0.9, 0.9]):
        _seed(11)
        m = BayesianTransitionModel(learning=PAPER)
        m.online_rl_agent.table.rng = np.random.default_rng(5)
        _play(m, [40.0, 20.0, 5.0, 2.0])
        res = {"success": True, "negotiation_rounds": 4, "creditor_target_days": 30.0,
               "collection_days": 25.0}
        if manip:
            res["turn_manipulation"] = manip
        m.update_model(res)
        qa.append({k: v.copy() for k, v in m.online_rl_agent.table.q.items()})
    check(qa[0].keys() == qa[1].keys() and all(np.array_equal(qa[0][k], qa[1][k]) for k in qa[0]),
          "turn_manipulation ignored with step reward off")
    print("  1 defaults: paper config, 392 keys, same init stream, terminal-only TD, manip ignored  OK")


# ---------------------------------------------------------------- 2
def t_config():
    c = qs.LearningConfig.from_env({"EMOMAS_STEP_REWARD": "1", "EMOMAS_DOUBLE_Q": "true",
                                    "EMOMAS_GAP_TIERS": "4", "EMOMAS_STEP_WEIGHT": "0.5",
                                    "EMOMAS_MANIP_PENALTY": "0.25"})
    check(c.step_reward and c.double_q and c.gap_tiers == 4 and not c.is_paper, "env flags on")
    check(c.step_weight == 0.5 and c.manip_penalty == 0.25 and c.n_states == 784, "env numbers")
    check(not qs.LearningConfig.from_env({"EMOMAS_DOUBLE_Q": "off"}).double_q, "off parses")
    for bad in ({"gap_tiers": 3}, {"step_weight": -1}, {"gap_cap": 0}):
        try:
            qs.LearningConfig(**bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    os.environ["EMOMAS_DOUBLE_Q"] = "1"
    try:
        check(BayesianTransitionModel().online_rl_agent.table.double, "model reads env")
        check(not BayesianTransitionModel(learning=PAPER).online_rl_agent.table.double,
              "explicit config wins over env")
    finally:
        del os.environ["EMOMAS_DOUBLE_Q"]
    print("  2 config: env parsing, bad values refused, explicit config wins  OK")


# ---------------------------------------------------------------- 3
def t_step_reward():
    check(qs.potentials([None, 30.0, None, 15.0], 30.0) == [-1.0, -1.0, -1.0, -0.5],
          "unknown gaps take the nearest known potential")
    check(qs.potentials([None, None], 30.0) == [0.0, 0.0] and qs.potentials([9.0], None) == [0.0],
          "no gap / no target -> no shaping")
    check(qs.potentials([300.0], 30.0, cap=3.0) == [-3.0], "capped")

    on = qs.LearningConfig(step_reward=True)
    r_close = qs.step_rewards([30.0, 15.0, 3.0], 30.0, None, on)
    r_widen = qs.step_rewards([3.0, 15.0, 30.0], 30.0, None, on)
    check(r_close[0] > 0 and r_close[1] > 0, f"closing the gap pays {r_close}")
    check(r_widen[0] < 0 and r_widen[1] < 0, f"widening costs {r_widen}")
    r_manip = qs.step_rewards([30.0, 15.0, 3.0], 30.0, [0.0, 1.0, 0.0], on)
    check(abs((r_close[1] - r_manip[1]) - on.manip_penalty) < 1e-12 and r_close[0] == r_manip[0],
          "manipulation costs kappa * m on its own turn only")
    # gamma = 1: the gap terms telescope to -Phi(s_0) (Phi(terminal) = 0)
    r1 = qs.step_rewards([30.0, 15.0, 3.0], 30.0, None, on, gamma=1.0)
    check(abs(sum(r1) - 1.0) < 1e-12, "telescopes to -Phi(s0)")

    # policy invariance: converged Q with shaping = converged Q without - w * Phi(s)
    steps = [("N|N|early|large", "J"), ("J|N|early|large", "N"), ("N|N|middle|small", "S")]
    gaps = [30.0, 15.0, 3.0]
    phi = qs.potentials(gaps, 30.0)
    plain, shaped = qs.TabularQ(seed=1), qs.TabularQ(seed=1)
    sr = qs.step_rewards(gaps, 30.0, None, on)
    for _ in range(600):
        plain.learn_episode(steps, 1.5)
        shaped.learn_episode(steps, 1.5, sr)
    for (k, a), p in zip(steps, phi):
        i = qs.EMOTION_TO_IDX[a]
        check(abs(shaped.q[k][i] - (plain.q[k][i] - on.step_weight * p)) < 1e-3,
              f"Q' = Q - w*Phi at {k}: {shaped.q[k][i]} vs {plain.q[k][i]} - {p}")
    try:
        plain.learn_episode(steps, 1.0, [0.0])
        raise AssertionError("wrong-length step rewards accepted")
    except ValueError:
        pass

    # end to end: same play, step reward on; a manipulative side learns lower Q
    def run(manip):
        _seed(21)
        m = BayesianTransitionModel(learning=on)
        m.online_rl_agent.table.rng = np.random.default_rng(9)
        _play(m, [0.0, 40.0, 20.0, 5.0], known=[False, True, True, True])
        steps = [(t["rl_state_key"], t["selected_emotion"]) for t in m.turns]
        gaps = [t["gap"] for t in m.turns]
        m.update_model({"success": True, "negotiation_rounds": 4, "creditor_target_days": 30.0,
                        "collection_days": 25.0, "turn_manipulation": manip})
        return m, steps, gaps

    m0, steps0, gaps0 = run([0.0] * 4)
    m1, steps1, _ = run([0.9] * 4)
    check(gaps0[0] is None and gaps0[1:] == [40.0, 20.0, 5.0], f"unknown opening gap kept as None {gaps0}")
    check(steps0 == steps1, "same play both runs")
    q0 = [m0.online_rl_agent.table.q[k][qs.EMOTION_TO_IDX[a]] for k, a in steps0]
    q1 = [m1.online_rl_agent.table.q[k][qs.EMOTION_TO_IDX[a]] for k, a in steps1]
    check(all(b < a for a, b in zip(q0, q1)), f"manipulation lowers every visited Q {q0} {q1}")
    print("  3 step reward: potentials, closing pays, manipulation costs, Q' = Q - w*Phi, end to end  OK")


# ---------------------------------------------------------------- 4
def t_double_q():
    t = qs.TabularQ(seed=2, double=True)
    k = "N|N|early|small"
    check(np.array_equal(t.raw(k, "a"), t.raw(k, "b")), "Q_B starts as a copy of Q_A")
    check(np.allclose(t.values(k), 0.5 * (t.raw(k, "a") + t.raw(k, "b"))), "policy reads the mean")
    steps = [("N|N|early|small", "J"), ("J|N|early|small", "N"), ("N|A|middle|large", "S")]
    for _ in range(40):
        a0 = {kk: t.raw(kk, "a").copy() for kk, _ in steps}
        b0 = {kk: t.raw(kk, "b").copy() for kk, _ in steps}
        t.learn_episode(steps, 1.5)
        for kk, _ in steps:
            moved = (not np.array_equal(a0[kk], t.raw(kk, "a"))) + (not np.array_equal(b0[kk], t.raw(kk, "b")))
            check(moved == 1, "each update moves exactly one table")
    for _ in range(1500):
        t.learn_episode(steps, 1.5)
    v = [t.values(kk)[qs.EMOTION_TO_IDX[a]] for kk, a in steps]
    check(abs(v[2] - 1.5) < 1e-3 and abs(v[1] - 1.35) < 0.01 and abs(v[0] - 1.215) < 0.02,
          f"double Q converges to the discounted return {v}")

    # maximisation bias: s1 has 7 actions, all with zero-mean noisy reward.
    # True Q(s0) = 0. Single Q overestimates (max of noisy means), double Q much less.
    # Averaged over the last 2000 of 3000 episodes and 3 seeds, so it measures
    # bias, not the noise of a constant step size.
    def bias(double):
        vals = []
        for seed in range(3):
            tq = qs.TabularQ(seed=seed, double=double)
            rng = np.random.default_rng(100 + seed)
            for i in range(3000):
                a = qs.EMOTIONS[int(rng.integers(7))]
                tq.learn_episode([("N|N|early|small", "N"), ("N|N|middle|small", a)], float(rng.normal()))
                if i >= 1000:
                    vals.append(tq.values("N|N|early|small")[qs.EMOTION_TO_IDX["N"]])
        return float(np.mean(vals))
    single, double = bias(False), bias(True)
    check(single > 0.15 and abs(double) < 0.08, f"double Q cuts the bias: single {single:.3f} double {double:.3f}")
    print(f"  4 double Q: one table per update, converges, bias single {single:.2f} vs double {double:.2f}  OK")


# ---------------------------------------------------------------- 5
def t_gap_tiers():
    check(qs.gap_tier(2.0, 30.0) == "near_win", "<=10% -> near_win")
    check(qs.gap_tier(20.0, 30.0, prev_gap=25.0) == "narrowing", "shrank > 2% of T -> narrowing")
    check(qs.gap_tier(20.0, 30.0, prev_gap=20.3) == "wide", "> 25% and not shrinking -> wide")
    check(qs.gap_tier(6.0, 30.0, prev_gap=6.0) == "stalled", "10-25% and not shrinking -> stalled")
    check(qs.gap_tier(6.0, 30.0, prev_gap=4.0) == "stalled", "widening is not narrowing")
    check(qs.gap_tier(9.0, None, gap_large=True) == "wide" and qs.gap_tier(9.0, None, gap_large=False) == "stalled",
          "no target -> wide/stalled from gap_large")
    keys4 = qs.all_state_keys(4)
    check(len(keys4) == len(set(keys4)) == 784 == qs.N_STATES4, "784 states")
    check(len(qs.all_state_keys()) == 392, "default still 392")
    try:
        qs.state_key("N", "N", "early", False, "small")
        raise AssertionError("bad tier accepted")
    except ValueError:
        pass

    _seed(5)
    m = BayesianTransitionModel(learning=qs.LearningConfig(gap_tiers=4))
    outs = _play(m, [0.0, 20.0, 12.0, 2.0], known=[False, True, True, True])
    tiers = [o["rl_state_key"].rsplit("|", 1)[1] for o in outs]
    check(tiers == ["stalled", "wide", "narrowing", "near_win"], f"tiers from the play {tiers}")
    check(all("gap_" in o["context_key"] and "near_win" not in o["context_key"] for o in outs),
          "orchestrator context key keeps small/large")
    m.update_model({"success": True, "negotiation_rounds": 4, "creditor_target_days": 30.0,
                    "collection_days": 28.0})
    check(all(k.rsplit("|", 1)[1] in qs.GAPS4 for k in m.online_rl_agent.table.q), "Q keys are 4-tier")
    print(f"  5 gap tiers: rules, 784 states, model keys {tiers}, orchestrator key unchanged  OK")


# ---------------------------------------------------------------- 6
def t_persistence():
    from character.character import Character
    d = tempfile.mkdtemp(prefix="learnselftest_")
    try:
        shutil.copytree(os.path.join(ROOT, "characters"), os.path.join(d, "characters"))
        shutil.copy(os.path.join(ROOT, "slots.yaml"), os.path.join(d, "slots.yaml"))
        os.makedirs(os.path.join(d, "mem_banks"))
        ch = Character.for_slot("node_a", d)

        both = qs.LearningConfig(double_q=True, step_reward=True)
        m = BayesianTransitionModel(learning=both)
        _play(m, [40.0, 20.0, 5.0, 2.0])
        m.update_model({"success": True, "negotiation_rounds": 4, "creditor_target_days": 30.0,
                        "collection_days": 25.0, "turn_manipulation": [0.1, 0.2, 0.1, 0.0]})
        ch.save_emotion_model(m)
        m2 = BayesianTransitionModel(learning=both)
        check(ch.load_emotion_model(m2), "loaded")
        t1, t2 = m.online_rl_agent.table, m2.online_rl_agent.table
        check(t2.q_b and all(np.array_equal(t1.q_b[k], t2.q_b[k]) for k in t1.q_b), "Q_B round-trips")
        check(all(np.array_equal(t1.q[k], t2.q[k]) for k in t1.q), "Q_A round-trips")

        # the same file into a paper model: Q_A loads, Q_B is kept but unused
        m3 = BayesianTransitionModel(learning=PAPER)
        ch.load_emotion_model(m3)
        check(all(np.array_equal(t1.q[k], m3.online_rl_agent.table.q[k]) for k in t1.q), "paper model reads Q_A")

        # a 2-tier table is not mixed into a 4-tier run
        m4 = BayesianTransitionModel(learning=qs.LearningConfig(gap_tiers=4))
        ch.load_emotion_model(m4)
        check(m4.online_rl_agent.table.q == {}, "2-tier Q not loaded into a 4-tier model")
        check(len(m4.orchestrator.agent_reliability) == len(m.orchestrator.agent_reliability),
              "orchestrator state still loaded")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("  6 persistence: Q_A/Q_B and config saved, tier mismatch starts Q fresh  OK")


def main():
    print("EmoMAS learning-upgrade selftest")
    t_defaults_are_paper()
    t_config()
    t_step_reward()
    t_double_q()
    t_gap_tiers()
    t_persistence()
    print("LEARNING OK: defaults are the paper's; step reward, double Q and 4 gap tiers work when on.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
