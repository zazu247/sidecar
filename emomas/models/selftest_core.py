"""
EmoMAS core checks (docs/bugfix-log-2026-12-05.md items 7-13). Run from emomas/:  python models/selftest_core.py

No LLM is called. If langgraph / langchain are not installed (a bare venv), small
stand-ins are registered so the negotiator modules import; the pod image has the
real packages.

Covers:
  - units + parsing: student minutes past 8 PM, no truncation, 0 is an offer
  - unit-aware agreement tolerance and gap category
  - 392-state Q-table: coverage, softmax tau 0.1, gamma 0.9, Q ~ N(0, 0.01),
    every turn updated, reward from compute_utility
  - crisis phase reachable; temperature clamp [0.1, 1.1] with crisis x0.7
  - orchestrator moves only the (agent, context, emotion) cells a negotiation used
  - update_model works after the negotiator's reset() (it never did before)
  - collection rate from the scenario's own target, not a 30-day default
"""

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # emomas/
# This test checks the paper's default setup only: drop any learning-upgrade
# switches (q_state.LearningConfig env vars) left in the shell.
for _k in [k for k in os.environ if k.startswith("EMOMAS_")]:
    del os.environ[_k]


def _stub_missing():
    try:
        import langgraph.graph  # noqa: F401
        import langchain_core.messages  # noqa: F401
        import llm.llm_wrapper  # noqa: F401
        return False
    except Exception:
        pass

    class _Msg:
        def __init__(self, content=""):
            self.content = content

    class _Graph:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return lambda *a, **k: None

    lg = types.ModuleType("langgraph"); lgg = types.ModuleType("langgraph.graph")
    lgg.StateGraph, lgg.END, lgg.START = _Graph, "END", "START"
    lc = types.ModuleType("langchain_core"); lcm = types.ModuleType("langchain_core.messages")
    lcm.HumanMessage = lcm.AIMessage = _Msg
    wr = types.ModuleType("llm.llm_wrapper")

    class LLMWrapper:
        def __init__(self, *a, **k):
            pass

        def invoke(self, *a, **k):
            raise RuntimeError("no LLM in selftest")

    wr.LLMWrapper = LLMWrapper
    sys.modules.update({"langgraph": lg, "langgraph.graph": lgg, "langchain_core": lc,
                        "langchain_core.messages": lcm, "llm.llm_wrapper": wr})
    return True


STUBBED = _stub_missing()

import numpy as np  # noqa: E402
from llm import time_parse as tp  # noqa: E402
from models import q_state as qs  # noqa: E402


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def t_units_and_parsing():
    check(tp.bedtime_minutes("10:30 PM") == 150.0, "10:30 PM -> 150")
    check(tp.bedtime_minutes("12:30 AM") == 270.0, "12:30 AM -> 270 (same night)")
    check(tp.bedtime_minutes("8:30 PM") == 30.0, "8:30 PM stays positive")
    check(tp.extract_time_fallback("Let's say 10:30 PM.", "student") == 150.0, "student clock")
    check(tp.extract_time_fallback("90 minutes past 8 PM", "student") == 90.0, "student minutes")
    check(tp.extract_time_fallback("30 minutes past 9 PM", "student") == 90.0, "legacy 9 PM wording")
    check(tp.extract_time_fallback("about 2 hours", "disaster") == 120.0, "disaster hours->minutes")
    check(tp.extract_time_fallback("2 weeks", "debt") == 14.0, "weeks->days")
    check(tp.extract_time_fallback("45 minutes", "debt") is None, "no minutes->0 days")
    check(tp.parse_llm_number("22.5") == 22.5, "no truncation")
    check(tp.parse_llm_number("0") == 0.0, "0 is an offer")
    check(tp.parse_llm_number("NONE") is None, "NONE")
    check(tp.unit("student") == "minutes", "student unit")

    from llm.negotiator import DebtNegotiator as Simple
    from llm.negotiator_multiagent import DebtNegotiator as Multi
    for cls in (Simple, Multi):
        n = cls.__new__(cls)
        n.scenario_type = "student"

        class _Fail:
            def invoke(self, *a, **k):
                raise RuntimeError("offline")

        n.llm_creditor = _Fail()
        check(n.extract_days("How about 11:15 PM?") == 195.0, f"{cls.__module__} fallback")
        check(n.get_time_unit() == "minutes", f"{cls.__module__} unit")
    print("  units/parsing: minutes past 8 PM, no truncation, both negotiators  OK")


def t_agreement_and_gap():
    check(tp.is_agreement(150, 162, "student"), "12 min apart = agreement for bedtime")
    check(not tp.is_agreement(150, 170, "student"), "20 min apart is not")
    check(tp.is_agreement(30, 35, "debt") and not tp.is_agreement(30, 36, "debt"), "debt 5 days")
    check(not tp.is_agreement(0, None, "debt"), "missing offer")
    check(tp.gap_is_large(20, 60) and not tp.gap_is_large(10, 60), "gap vs target")
    check(tp.outcome_ratio(30, 60) == 0.5 and tp.outcome_ratio(30, 20) == 1.0, "ratio")
    check(tp.outcome_ratio(30, None) == 0.0, "no agreement -> 0")
    print("  agreement tolerance per unit; gap category vs target  OK")


def t_qtable():
    keys = qs.all_state_keys()
    check(len(keys) == 392 == qs.N_STATES == len(set(keys)), "392 states")
    seen = {qs.state_key(c, d, p, g) for c in qs.EMOTIONS for d in qs.EMOTIONS
            for p in qs.PHASES for g in (False, True)}
    check(seen == set(keys), "state_key covers all 392")
    check(qs.state_key("happy", "angry", "crisis", True) == "J|A|crisis|large", "names map to codes")
    check((qs.ALPHA, qs.GAMMA, qs.TAU) == (0.1, 0.9, 0.1), "alpha/gamma/tau")
    p = qs.softmax(np.array([1000.0, 0, 0, 0, 0, 0, 0]))
    check(np.isfinite(p).all() and p[0] > 0.999, "softmax stable")

    q = qs.TabularQ(seed=1)
    init = np.concatenate([q.values(k) for k in keys])
    check(abs(init.mean()) < 0.003 and 0.008 < init.std() < 0.012, f"N(0,0.01) init {init.std()}")

    steps = [("N|N|early|small", "J"), ("J|N|early|small", "N"), ("N|A|middle|large", "S")]
    before = [q.values(k)[qs.EMOTION_TO_IDX[a]] for k, a in steps]
    q.learn_episode(steps, reward=1.5)
    after = [q.values(k)[qs.EMOTION_TO_IDX[a]] for k, a in steps]
    check(all(abs(a - b) > 1e-9 for a, b in zip(after, before)), "every turn updated")
    for _ in range(300):
        q.learn_episode(steps, reward=1.5)
    v = [q.values(k)[qs.EMOTION_TO_IDX[a]] for k, a in steps]
    check(abs(v[2] - 1.5) < 1e-3 and abs(v[1] - 0.9 * 1.5) < 0.01 and abs(v[0] - 0.81 * 1.5) < 0.02,
          f"converges to gamma-discounted return {v}")

    check(abs(qs.terminal_reward(True, 30, 20) - (1 + 1 / 3)) < 1e-9, "O_i lower_is_better")
    check(qs.terminal_reward(True, 30, 90) == 0.0, "O_i clipped at -1")
    check(qs.terminal_reward(False, 30, None) == qs.FAILURE_REWARD, "breakdown")
    check(qs.terminal_reward(True, 30, 40, "higher_is_better") > 1.0, "direction respected")
    print("  392-state Q: coverage, N(0,0.01), softmax, per-turn TD, gamma 0.9, O_i reward  OK")


def t_crisis():
    check(qs.phase_for(2) == "early" and qs.phase_for(5) == "middle" and qs.phase_for(9) == "late", "phases")
    check(qs.is_crisis(["A", "N", "F"]), "2 of last 3 negative")
    check(not qs.is_crisis(["A", "N", "N"]), "1 of 3")
    check(qs.is_crisis(["N", "N", "N"], [5, 8, 12]), "gap widened twice")
    check(not qs.is_crisis(["N"] * 3, [12, 8, 9]), "gap not widening")
    print("  crisis phase reachable (negativity / widening gap)  OK")


def _bayes():
    from models.bayesian_multiagent import BayesianTransitionModel, BayesianTransitionOrchestrator
    return BayesianTransitionModel, BayesianTransitionOrchestrator


def t_orchestrator_targeted_update():
    _, Orch = _bayes()
    o = Orch()
    for ck in ("c1", "c2", "c3"):
        for ag in ("GameTheory", "OnlineRL"):
            _ = o.agent_reliability[(ag, ck)]
    snap = {k: v.copy() for k, v in o.agent_reliability.items()}
    perf = {"GameTheory": {"total_predictions": 2, "correct_predictions": 2,
                           "total_confidence": 1.6, "correct_confidence": 1.6},
            "OnlineRL": {"total_predictions": 2, "correct_predictions": 0,
                         "total_confidence": 1.0, "correct_confidence": 0.0}}
    o.learn_from_trajectory(perf, success=True, negotiation_rounds=2, collection_rate=1.0,
                            visits=[("GameTheory", "c1", "J"), ("GameTheory", "c2", "N")])
    changed = {k for k, v in o.agent_reliability.items() if not np.allclose(v, snap.get(k, v))}
    check(changed == {("GameTheory", "c1"), ("GameTheory", "c2")}, f"only visited cells: {changed}")
    J, N = qs.EMOTION_TO_IDX["J"], qs.EMOTION_TO_IDX["N"]
    d1 = o.agent_reliability[("GameTheory", "c1")] - snap[("GameTheory", "c1")]
    check(d1[J] > 0 and np.count_nonzero(d1) == 1, "only the played emotion")
    check(o.agent_reliability[("GameTheory", "c2")][N] > snap[("GameTheory", "c2")][N], "c2/N up")

    snap = {k: v.copy() for k, v in o.agent_reliability.items()}
    o.learn_from_trajectory(perf, success=False, negotiation_rounds=2,
                            visits=[("GameTheory", "c3", "A")])
    A = qs.EMOTION_TO_IDX["A"]
    check(o.agent_reliability[("GameTheory", "c3")][A] < snap[("GameTheory", "c3")][A], "failure lowers")
    check(np.allclose(o.agent_reliability[("GameTheory", "c1")], snap[("GameTheory", "c1")]), "c1 untouched")
    print("  orchestrator: only visited (agent, context, emotion) cells move  OK")


def t_bayesian_end_to_end():
    Model, _ = _bayes()
    np.random.seed(3)
    m = Model()
    debtor = ["N", "A", "F", "D"]
    phases, temps, keys = [], [], []
    for r, d in enumerate(debtor, start=1):
        out = m.select_emotion({"round": r, "debtor_emotion": d, "current_emotion": m.current_emotion,
                                "gap_size": 40.0, "target_value": 30.0, "gap_large": True})
        phases.append(out["phase"]); temps.append(out["temperature"]); keys.append(out["context_key"])
        check(out["context_key"] and out["rl_state_key"].endswith("|large"), "keys returned")
    check(phases[0] == "early" and phases[2] == "crisis", f"crisis reached: {phases}")
    check(all(0.1 <= t <= 1.1 for t in temps), "clamp [0.1,1.1]")
    rl_keys = [t["rl_state_key"] for t in m.turns]
    rel_before = {k: v.copy() for k, v in m.orchestrator.agent_reliability.items()}
    q_before = {k: m.online_rl_agent.q_table[k].copy() for k in rl_keys}

    m.reset()                            # the negotiator resets before update_model
    m.update_model({"success": True, "negotiation_rounds": 8, "creditor_target_days": 30.0,
                    "collection_days": 20.0, "emotion_sequence": list(m.emotion_history)})
    check(all(not np.allclose(m.online_rl_agent.q_table[k], q_before[k]) for k in rl_keys),
          "RL learned every turn after reset()")
    moved = {k for k, v in m.orchestrator.agent_reliability.items()
             if k not in rel_before or not np.allclose(v, rel_before[k])}
    check(moved and all(ck in keys for _, ck in moved), "reliability moved only in visited contexts")
    check(m.turns == [], "episode cleared")

    temp_m = Model()
    from models.bayesian_multiagent import TransitionContext
    ctx = TransitionContext("N", "N", "early", 1, [], 0, 0.5, 0.0)
    check(abs(temp_m._calculate_temperature(0.2, ctx) - 1.1) < 1e-9, "low-confidence early -> 1.1 (was 1.0)")
    ctx.negotiation_phase = "crisis"
    check(abs(temp_m._calculate_temperature(0.2, ctx) - 0.7 * 1.5 * 0.7) < 1e-9, "crisis x0.7")
    print("  Bayesian model: crisis phase, context_key, clamp 1.1, learns after reset()  OK")


def t_qlearning_baseline():
    from models.rl_agents import QLearningEmotionModel
    m = QLearningEmotionModel(seed=0)
    keys = []
    current = "neutral"
    for r, d in enumerate(["neutral", "angry", "fear"], start=1):
        out = m.select_emotion({"round": r, "debtor_emotion": d,
                                "current_emotion": current,
                                "gap_size": 5.0, "target_value": 30.0})
        current = out["emotion"]
        keys.append(out["state_key"])
        check(out["emotion"] in m.emotions, "name returned")
    check(keys[0] == "N|N|early|small" and keys[2].split("|")[2] == "crisis", f"state key {keys}")
    snap = {k: m.q_table[k].copy() for k in keys}
    m.reset()                            # the simple negotiator also resets first
    m.update_model(True, 20.0, 30.0)
    check(all(not np.allclose(m.q_table[k], snap[k]) for k in keys), "every turn updated after reset()")
    check(m.discount_factor == 0.9 and m.total_episodes == 1, "gamma 0.9")
    print("  Q-learning baseline: 392-state key, learns every turn after reset()  OK")


def t_everyday_domains():
    """The runner accepts the three everyday domains: preprocessing, prompts,
    units, direction and extraction, from the real CSVs in emomas/data."""
    from utils.preprocessing import preprocess_all_scenarios
    from llm.prompt_templates import PromptTemplates
    data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    expect = {"freelance_rate": ("higher_is_better", "USD/hour"),
              "appointment_booking": ("lower_is_better", "days"),
              "tax_payment_plan": ("lower_is_better", "USD/month")}
    emo = {"emotion_text": "calm"}
    for name, (direction, unit) in expect.items():
        csv_path = os.path.join(data, f"{name}_scenarios.csv")
        for st in (name, "auto"):
            sc = preprocess_all_scenarios(csv_path, scenario_type=st, n_scenarios=3)
            check(len(sc) == 3 and sc[0]["id"].startswith(name), f"{name} preprocess ({st})")
        s = sc[0]
        check(PromptTemplates.detect_scenario_type(s["metadata"]) == name, f"{name} detected")
        check(tp.direction(name) == direction and tp.unit(name) == unit, f"{name} unit/direction")
        check(s["seller"]["target_price"] != s["buyer"]["target_price"], f"{name} gap")
        # seller wants the better side of the buyer's opening
        better = (s["seller"]["target_price"] > s["buyer"]["target_price"]) == (direction == "higher_is_better")
        check(better, f"{name} seller target better than opponent opening")
        cp = PromptTemplates.get_creditor_prompt(name, s["seller"], emo, "", s["metadata"])
        dp = PromptTemplates.get_debtor_prompt(name, s["buyer"], "", s["metadata"], "")
        check(str(s["seller"]["target_price"]) in cp and "creditor" not in cp.lower(), f"{name} seller prompt")
        check(str(s["buyer"]["target_price"]) in dp and "creditor" not in dp.lower(), f"{name} buyer prompt")
        check("{" not in PromptTemplates.get_time_extraction_prompt(name).replace("{message}", ""),
              f"{name} extraction prompt formatted")
        check(PromptTemplates.everyday_tactics(name, "pressure"), f"{name} tactics")
    check(tp.extract_time_fallback("I can do $45 per hour", "freelance_rate") == 45.0, "rate parse")
    check(tp.extract_time_fallback("How about $1,200 a month?", "tax_payment_plan") == 1200.0, "monthly parse")
    check(tp.extract_time_fallback("I can fit you in 2 weeks", "appointment_booking") == 14.0, "days parse")
    check(tp.outcome_ratio(50, 40, "higher_is_better") == 0.8, "higher_is_better ratio")
    check(tp.outcome_ratio(50, 60, "higher_is_better") == 1.0, "higher_is_better at/above target")
    check(tp.is_agreement(45, 46.5, "freelance_rate") and not tp.is_agreement(45, 48, "freelance_rate"),
          "rate tolerance")
    print("  everyday domains: preprocess, detect, prompts, units, direction, parsing  OK")


def t_summary_targets():
    """Summaries use the result's real target; no 30-day default."""
    from utils.statistical_analysis import extract_results_from_negotiations
    check(tp.result_target({}) is None and tp.result_ratio({"collection_days": 20}) is None,
          "no target -> None, not 30")
    check(tp.result_target({"creditor_target_days": 45}) == 45.0, "real target kept")
    r = {"creditor_target_days": 50.0, "collection_days": 40.0, "utility_direction": "higher_is_better"}
    check(tp.result_ratio(r) == 0.8, "freelance summary ratio uses direction")
    check(tp.result_ratio({"creditor_target_days": 7.0, "collection_days": 14.0}) == 0.5, "days ratio")
    _, rates, _ = extract_results_from_negotiations(
        [{"final_state": "accept", "collection_days": 40.0, "creditor_target_days": 50.0,
          "utility_direction": "higher_is_better"},
         {"final_state": "accept", "collection_days": 60.0}], scenarios=[])
    check(rates == [0.8, 0.0], f"stats: own target/direction, missing target -> 0 not 30-day ({rates})")
    print("  summaries: real target or none (no 30-day default), direction-aware  OK")


def main():
    print(f"EmoMAS core selftest{' (langgraph/langchain stubbed)' if STUBBED else ''}")
    t_units_and_parsing()
    t_agreement_and_gap()
    t_qtable()
    t_crisis()
    t_orchestrator_targeted_update()
    t_bayesian_end_to_end()
    t_qlearning_baseline()
    t_everyday_domains()
    t_summary_targets()
    print("CORE OK: units, agreement, 392-state Q-learning, crisis, clamp, targeted reliability.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
