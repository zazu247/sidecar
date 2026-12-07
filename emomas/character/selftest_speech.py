"""
Self-test for the per-turn speech card and the calibrated-scoring surfacing in
EmoMAS output (character/speech.py + models/bayesian_multiagent.py wiring).

Run from emomas/:  python character/selftest_speech.py

No LLM, GPU, server or database. Pure CPU. Covers:
  - ekman_label maps every EmoMAS code to an encoders.base.EKMAN_LABELS value
  - ekman_vector is a 7-way distribution (sums to 1) whose mode is the chosen
    emotion, even at low confidence
  - speech_card mirrors HOAH's speech keys (text, emotion, ekman) and carries
    the calibration block alongside (never inside the numeric ekman vector)
  - a calibrated BayesianTransitionModel surfaces policy_mode="calibrated" and a
    calibration block (weights gt/rl/coherence + distiller signals) in
    select_emotion output; the default (OFF) model surfaces neither
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # emomas/

from character.speech import ekman_label, ekman_vector, speech_card  # noqa: E402
from encoders.base import EKMAN_LABELS  # noqa: E402

FAILURES = []


def check(name, cond):
    print(f"  {'OK' if cond else 'XX'} {name}")
    if not cond:
        FAILURES.append(name)


def test_label_mapping():
    print("ekman_label mapping")
    expect = {"J": "joy", "S": "sadness", "A": "anger", "F": "fear",
              "Su": "surprise", "D": "disgust", "N": "neutral"}
    for code, label in expect.items():
        check(f"{code} -> {label}", ekman_label(code) == label and label in EKMAN_LABELS)
    check("unknown -> neutral", ekman_label("???") == "neutral")
    check("name 'happy' -> joy", ekman_label("happy") == "joy")


def test_vector():
    print("ekman_vector")
    v = ekman_vector("A", 0.6)
    check("7 floats", len(v) == 7)
    check("sums to 1", abs(sum(v) - 1.0) < 1e-3)
    check("mode is anger", v.index(max(v)) == EKMAN_LABELS.index("anger"))
    # Low confidence still keeps the chosen emotion the mode.
    v2 = ekman_vector("F", 0.01)
    check("low-confidence mode is fear", v2.index(max(v2)) == EKMAN_LABELS.index("fear"))
    check("low-confidence sums to 1", abs(sum(v2) - 1.0) < 1e-3)


def test_speech_card_shape():
    print("speech_card shape")
    emo_plain = {"emotion": "J", "confidence": 0.5}
    sc = speech_card("Let's find a fair split.", emo_plain)
    check("has text/emotion/ekman", set(("text", "emotion", "ekman")) <= set(sc))
    check("emotion is an Ekman label", sc["emotion"] in EKMAN_LABELS)
    check("text preserved", sc["text"] == "Let's find a fair split.")
    check("no calibration when absent", "calibration" not in sc)

    emo_cal = {"emotion": "A", "confidence": 0.7, "calibration": {
        "weights": {"gt": 0.5, "rl": 0.3, "coherence": 0.2},
        "chosen_specialist": "gt", "student_entropy": 1.2,
        "escalated": False, "used_distilled_coherence": True, "student_warm": True}}
    sc2 = speech_card("That offer is unacceptable.", emo_cal)
    check("calibration block present", "calibration" in sc2)
    cal = sc2["calibration"]
    check("weights carried", cal["weights"] == {"gt": 0.5, "rl": 0.3, "coherence": 0.2})
    check("distiller signals carried",
          cal["distiller"]["entropy"] == 1.2 and cal["distiller"]["escalate"] is False
          and cal["distiller"]["used_distilled_coherence"] is True)
    check("ekman stays numeric only (no labels inside)",
          all(isinstance(x, float) for x in sc2["ekman"]))


def test_model_surfacing():
    print("model surfaces calibration in EmoMAS output")
    from models.bayesian_multiagent import BayesianTransitionModel

    os.environ.pop("EMOMAS_CALIBRATED_SCORING", None)
    off = BayesianTransitionModel()
    out_off = off.select_emotion({"round": 1, "debtor_emotion": "A", "gap_size": 30,
                                  "gap_large": True, "debt_amount": 5000})
    check("default OFF: policy_mode bayesian", out_off["policy_mode"] == "bayesian")
    check("default OFF: no calibration block", "calibration" not in out_off)

    on = BayesianTransitionModel(calibrated_scoring=True)
    out_on = on.select_emotion({"round": 1, "debtor_emotion": "A", "gap_size": 30,
                                "gap_large": True, "debt_amount": 5000})
    check("calibrated: policy_mode calibrated", out_on["policy_mode"] == "calibrated")
    check("calibrated: calibration block present", "calibration" in out_on)
    cal = out_on.get("calibration", {})
    check("calibrated: weights has gt/rl/coherence",
          set(cal.get("weights", {})) == {"gt", "rl", "coherence"})
    check("calibrated: chosen_specialist is one of them",
          cal.get("chosen_specialist") in {"gt", "rl", "coherence"})
    # The speech card built from a real calibrated output carries the block.
    sc = speech_card("ok", out_on)
    check("speech_card from calibrated output has calibration", "calibration" in sc)


def main():
    print("Speech card + calibrated-output self-test\n")
    test_label_mapping()
    test_vector()
    test_speech_card_shape()
    test_model_surfacing()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        return 1
    print("All speech-card / calibrated-output checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
