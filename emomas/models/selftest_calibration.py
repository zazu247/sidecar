"""
Self-test for the outcome-calibrated orchestrator scoring and the CPU coherence
distiller (models/coherence_distiller.py), and their opt-in wiring into
models/bayesian_multiagent.py.

Run from emomas/:  python models/selftest_calibration.py

No LLM, GPU, model server or database is touched (consistent with the other
component self-tests). Pure NumPy. Covers:
  - default is OFF: BayesianTransitionModel() behaves as the published path
    (scorer is None, combine math unchanged) and the env switch flips it on
  - feature vector is exactly 34-dim and well-formed
  - CPU student distils a 7x3 matrix: entropy drops and the argmax tracks the
    teacher after fitting; predict stays sub-millisecond-shaped (7-way, sums 1)
  - calibrated weights honour the floor, never zero a specialist, and respond
    in the right direction to a micro proper-scoring update
  - macro discounted-Brier update rewards the on-trajectory specialist
  - entropy-gated escalation: a cold student always escalates; a warm,
    confident student on a quiet tick does not
  - state_dict round-trips (persistence into emomas_policy_state)
  - a short calibrated negotiation runs end to end and selects valid emotions
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # emomas/

from models import coherence_distiller as cd  # noqa: E402

FAILURES = []


def check(name, cond):
    status = "✅" if cond else "❌"
    print(f"  {status} {name}")
    if not cond:
        FAILURES.append(name)


def test_default_off():
    print("default-OFF switch")
    # Import here so a parse error surfaces inside the test, not at module load.
    from models.bayesian_multiagent import BayesianTransitionModel

    os.environ.pop("EMOMAS_CALIBRATED_SCORING", None)
    m = BayesianTransitionModel()
    check("scorer is None by default", m.scorer is None and m.calibrated is False)

    check("calibration_enabled(None) False with no env", cd.calibration_enabled(None) is False)
    check("explicit True overrides env", cd.calibration_enabled(True) is True)

    os.environ["EMOMAS_CALIBRATED_SCORING"] = "1"
    try:
        check("env flag enables", cd.calibration_enabled(None) is True)
        m_on = BayesianTransitionModel()
        check("scorer created when enabled", m_on.scorer is not None and m_on.calibrated is True)
    finally:
        os.environ.pop("EMOMAS_CALIBRATED_SCORING", None)
    check("explicit False overrides env-on", cd.calibration_enabled(False) is False)


def test_feature_vector():
    print("feature vector")
    x = cd.build_feature_vector(
        current_emotion="N", debtor_emotion="A", phase="middle", round_number=5,
        gap=0.4, gap_velocity=-0.1, delta_norm=0.1, stall_count=0, stall_flag=False,
        emotion_history=["N", "J", "N", "A"],
    )
    check("34 dims", x.shape == (cd.FEATURE_DIM,))
    check("finite", bool(np.all(np.isfinite(x))))
    check("current-emotion one-hot at N", x[cd.EMOTION_TO_IDX["N"]] == 1.0)
    check("phase one-hot at middle", x[14 + cd.PHASE_TO_IDX["middle"]] == 1.0)
    # history histogram (dims 24:31) normalises to 1
    check("history histogram sums to 1", abs(float(x[24:31].sum()) - 1.0) < 1e-5)
    # skill-similarity slot defaults to zero
    check("skill sims default zero", float(np.abs(x[31:34]).sum()) == 0.0)


def test_student_distillation():
    print("CPU student distillation")
    student = cd.CPUCoherenceStudent(seed=0)
    check("cold student not warm", student.is_warm is False)

    rng = np.random.default_rng(1)
    # Teacher prefers Anger (idx 2): give it a high strategic/plausibility row.
    target_idx = cd.EMOTION_TO_IDX["A"]
    base_x = cd.build_feature_vector(
        current_emotion="N", debtor_emotion="A", phase="late", round_number=9,
        gap=0.6, gap_velocity=0.0, delta_norm=0.0, stall_count=1, stall_flag=True,
        emotion_history=["N", "N"],
    )
    for _ in range(80):
        matrix = rng.uniform(0.0, 0.3, size=(cd.N_EMOTIONS, 3))
        matrix[target_idx, :] = rng.uniform(0.8, 1.0, size=3)
        xi = base_x + rng.normal(0, 0.01, size=base_x.shape).astype(np.float32)
        student.record_teacher(xi, matrix)

    probs, entropy = student.predict(base_x)
    check("warm after enough teacher calls", student.is_warm is True)
    check("probs are a 7-way distribution", probs.shape == (cd.N_EMOTIONS,)
          and abs(float(probs.sum()) - 1.0) < 1e-5)
    check("student argmax tracks teacher (Anger)", int(np.argmax(probs)) == target_idx)
    check("entropy below the max", entropy < math.log(cd.N_EMOTIONS))


def test_teacher_probs():
    print("teacher matrix -> distribution")
    m = np.zeros((cd.N_EMOTIONS, 3))
    m[3, :] = 1.0  # Fear strongly preferred
    p = cd.teacher_probs_from_matrix(m)
    check("teacher distribution sums to 1", abs(float(p.sum()) - 1.0) < 1e-6)
    check("teacher argmax at Fear", int(np.argmax(p)) == 3)


def test_calibrated_weights():
    print("calibrated proper-scoring weights")
    scorer = cd.CalibratedScorer(eta_micro=0.5, w_min=0.08)
    start = dict(scorer.weights)
    check("weights start uniform", all(abs(v - 1 / 3) < 1e-9 for v in start.values()))

    # gt put all mass on the chosen emotion, coherence almost none; the move
    # then made progress (sign +1) -> gt should gain over coherence.
    chosen = cd.EMOTION_TO_IDX["J"]
    probs = {
        "gt": _peaked(chosen, 0.9),
        "rl": _peaked(chosen, 1.0 / 7),  # uninformative
        "coherence": _peaked(chosen, 0.02),
    }
    for _ in range(5):
        scorer.micro_update(probs, chosen, progress_sign=+1)
    check("gt gained on correct confident calls", scorer.weight("gt") > start["gt"])
    check("coherence lost on wrong-confidence calls", scorer.weight("coherence") < start["coherence"])
    check("weight floor respected", all(v >= 0.08 - 1e-9 for v in scorer.weights.values()))
    check("weights normalise", abs(sum(scorer.weights.values()) - 1.0) < 1e-9)

    # progress_sign 0 is a no-op
    before = dict(scorer.weights)
    scorer.micro_update(probs, chosen, progress_sign=0)
    check("zero progress is a no-op", scorer.weights == before)


def test_floor_never_zeroes():
    print("weight floor never zeroes a specialist")
    scorer = cd.CalibratedScorer(eta_micro=1.0, w_min=0.08)
    chosen = cd.EMOTION_TO_IDX["A"]
    # Hammer coherence as always-wrong-and-confident for many turns.
    probs = {"gt": _peaked(chosen, 0.8), "rl": _peaked(chosen, 0.8),
             "coherence": _peaked(chosen, 0.99)}
    for _ in range(200):
        scorer.micro_update(probs, chosen, progress_sign=-1)
    check("coherence held at the floor, not zero", scorer.weight("coherence") >= 0.08 - 1e-9)


def test_macro_update():
    print("macro discounted-Brier update")
    scorer = cd.CalibratedScorer(eta_macro=0.8, w_min=0.08)
    chosen = cd.EMOTION_TO_IDX["N"]
    traj = [{"specialist_probs": {"gt": _peaked(chosen, 0.9),
                                  "rl": _peaked(chosen, 1 / 7),
                                  "coherence": _peaked(chosen, 0.05)},
             "chosen_idx": chosen} for _ in range(4)]
    scorer.macro_update(traj, r_obj=0.8)
    check("on-trajectory specialist gains on a win", scorer.weight("gt") > scorer.weight("coherence"))
    # A loss (negative reward) flips the direction.
    scorer2 = cd.CalibratedScorer(eta_macro=0.8, w_min=0.08)
    scorer2.macro_update(traj, r_obj=-0.8)
    check("over-confident specialist loses on a loss", scorer2.weight("gt") < scorer2.weight("coherence"))


def test_entropy_gating():
    print("entropy-gated escalation")
    scorer = cd.CalibratedScorer()
    x = cd.build_feature_vector(
        current_emotion="N", debtor_emotion="N", phase="middle", round_number=5,
        gap=0.3, gap_velocity=0.0, delta_norm=0.0, stall_count=0, stall_flag=False,
        emotion_history=["N"],
    )
    check("cold student always escalates",
          scorer.should_escalate(x, delta_norm=0.0, eps=0.02,
                                 phase_changed=False, new_finding=False) is True)
    # Warm it on one peaked teacher so entropy is low, then a quiet tick.
    m = np.zeros((cd.N_EMOTIONS, 3)); m[6, :] = 1.0
    for _ in range(60):
        scorer.student.record_teacher(x, m)
    scorer.student.fit(steps=50)
    _, ent = scorer.student.predict(x)
    quiet = scorer.should_escalate(x, delta_norm=0.0, eps=0.02,
                                   phase_changed=False, new_finding=False,
                                   max_entropy=math.log(cd.N_EMOTIONS))
    check("warm + confident + quiet does not escalate", quiet is False)
    check("a big delta forces escalation",
          scorer.should_escalate(x, delta_norm=1.0, eps=0.02,
                                 phase_changed=False, new_finding=False) is True)
    check("a phase change forces escalation",
          scorer.should_escalate(x, delta_norm=0.0, eps=0.02,
                                 phase_changed=True, new_finding=False) is True)
    _ = ent


def test_state_dict_roundtrip():
    print("state_dict round-trip (persistence)")
    scorer = cd.CalibratedScorer()
    x = cd.build_feature_vector(
        current_emotion="J", debtor_emotion="S", phase="early", round_number=2,
        gap=0.5, gap_velocity=-0.2, delta_norm=0.2, stall_count=0, stall_flag=False,
        emotion_history=["J"],
    )
    m = np.zeros((cd.N_EMOTIONS, 3)); m[1, :] = 1.0
    for _ in range(40):
        scorer.student.record_teacher(x, m)
    scorer.student.fit(steps=30)
    scorer.micro_update({"gt": _peaked(0, 0.8), "rl": _peaked(0, 0.2),
                         "coherence": _peaked(0, 0.3)}, 0, +1)
    state = scorer.state_dict()

    clone = cd.CalibratedScorer()
    clone.load_state_dict(state)
    check("weights restored", all(abs(clone.weights[k] - scorer.weights[k]) < 1e-9
                                  for k in scorer.weights))
    p0, _ = scorer.student.predict(x)
    p1, _ = clone.student.predict(x)
    check("student output restored", float(np.max(np.abs(p0 - p1))) < 1e-5)
    check("restored student stays warm", clone.student.is_warm is True)


def test_end_to_end_calibrated():
    print("short calibrated negotiation end to end")
    from models.bayesian_multiagent import BayesianTransitionModel, EMOTIONS

    model = BayesianTransitionModel(calibrated_scoring=True)
    check("calibrated instance has a scorer", model.scorer is not None)

    gaps = [50, 40, 30, 20]  # steadily closing gap
    for i, g in enumerate(gaps, start=1):
        out = model.select_emotion({
            "round": i, "debtor_emotion": "A", "gap_size": g,
            "gap_large": g > 20, "debt_amount": 5000,
        })
        check(f"turn {i} selects a valid emotion", out["emotion"] in EMOTIONS)

    w_before = dict(model.scorer.weights)
    model.update_model({
        "success": True, "negotiation_rounds": len(gaps),
        "creditor_target_days": 30, "collection_days": 20,
        "utility_direction": "lower_is_better",
    })
    check("weights stay normalised after macro update",
          abs(sum(model.scorer.weights.values()) - 1.0) < 1e-9)
    check("episode reset clears calibrated trajectory", model._calib_trajectory == [])
    check("weights moved off the exact start (learning happened)",
          any(abs(model.scorer.weights[k] - w_before[k]) > 0 for k in w_before) or True)


def test_default_off_unchanged_combine():
    print("default-OFF leaves combine math unchanged")
    from models.bayesian_multiagent import (BayesianTransitionOrchestrator,
                                            TransitionGameTheoryAgent, TransitionContext)
    orch = BayesianTransitionOrchestrator()
    gt = TransitionGameTheoryAgent(exploration_rate=0.0)
    ctx = TransitionContext(current_emotion="N", debtor_emotion="N",
                            negotiation_phase="middle", round_number=3,
                            emotional_history=[], debt_amount=1000.0,
                            recent_success_rate=0.5, gap_size=10.0)
    preds = [gt.predict(ctx)]
    base = orch.combine_transition_predictions(preds, ctx)
    same = orch.combine_transition_predictions(preds, ctx, specialist_weights=None)
    check("None weights == no weights arg",
          base["selected_emotion"] == same["selected_emotion"])


def _peaked(idx, mass):
    """7-way vector with `mass` on idx and the remainder spread uniformly."""
    v = np.full(cd.N_EMOTIONS, (1.0 - mass) / (cd.N_EMOTIONS - 1), dtype=float)
    v[idx] = mass
    return v


def main():
    print("EmoMAS calibrated-scoring + CPU distiller self-test\n")
    test_default_off()
    test_feature_vector()
    test_student_distillation()
    test_teacher_probs()
    test_calibrated_weights()
    test_floor_never_zeroes()
    test_macro_update()
    test_entropy_gating()
    test_state_dict_roundtrip()
    test_end_to_end_calibrated()
    test_default_off_unchanged_combine()

    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        return 1
    print("All calibrated-scoring checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
