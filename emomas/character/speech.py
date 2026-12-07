"""
Per-turn speech card for character matches.

A compact, reader-friendly view of one character's spoken turn, shaped to match
the HOAH tool's per-situation *speech* payload (same three keys: ``text``,
``emotion`` as an Ekman label, and ``ekman`` as 7 floats in
``encoders.base.EKMAN_LABELS`` order), so one reader handles both HOAH's speech
and this per-turn card.

The EmoMAS calibration block (chosen emotion, the proper-scoring specialist
weights, and the CPU coherence-distiller signals) is carried *alongside* the
packet-shaped fields, under ``calibration`` — never folded into the numeric
``ekman`` vector, which stays a plain distribution (HOAH's packets are
numbers-only by design).
"""

from typing import Any, Dict, List

from encoders.base import EKMAN_LABELS
from models import q_state

# EmoMAS emotion codes (J, S, A, F, Su, D, N) -> Ekman label vocabulary.
_CODE_TO_EKMAN = {
    "J": "joy", "S": "sadness", "A": "anger", "F": "fear",
    "Su": "surprise", "D": "disgust", "N": "neutral",
}


def ekman_label(emotion: Any) -> str:
    """Map an EmoMAS code/name to one of ``EKMAN_LABELS`` (default ``neutral``)."""
    return _CODE_TO_EKMAN.get(q_state.to_code(emotion), "neutral")


def ekman_vector(emotion: Any, confidence: Any) -> List[float]:
    """A 7-float distribution over ``EKMAN_LABELS`` peaked on the chosen emotion,
    using the EmoMAS confidence as the peak mass. The chosen emotion is always
    the mode, even at low confidence."""
    label = ekman_label(emotion)
    try:
        conf = float(confidence)
    except (TypeError, ValueError):
        conf = 0.0
    conf = min(max(conf, 0.0), 1.0)
    n = len(EKMAN_LABELS)
    other = (1.0 - conf) / (n - 1)
    # Keep the chosen emotion the strict mode even when confidence is tiny (a
    # bare edge over the uniform mass, rather than an exact tie).
    peak = conf if conf > other else other * (1.0 + 1e-3)
    v = [other] * n
    v[EKMAN_LABELS.index(label)] = peak
    total = sum(v)
    v = [x / total for x in v] if total > 0 else [1.0 / n] * n
    return [round(x, 4) for x in v]


def speech_card(text: str, emo: Dict[str, Any]) -> Dict[str, Any]:
    """Build the per-turn speech card from a character's spoken ``text`` and the
    EmoMAS ``select_emotion`` result ``emo``. The ``calibration`` block appears
    only when the model ran with calibrated scoring on."""
    label = ekman_label(emo.get("emotion"))
    card: Dict[str, Any] = {
        "text": text or "",
        "emotion": label,
        "ekman": ekman_vector(emo.get("emotion"), emo.get("confidence", 0.0)),
    }
    calib = emo.get("calibration")
    if calib:
        card["calibration"] = {
            "emotion": label,
            "weights": calib.get("weights"),
            "chosen_specialist": calib.get("chosen_specialist"),
            "distiller": {
                "entropy": calib.get("student_entropy"),
                "escalate": calib.get("escalated"),
                "used_distilled_coherence": calib.get("used_distilled_coherence"),
                "warm": calib.get("student_warm"),
            },
        }
    return card
