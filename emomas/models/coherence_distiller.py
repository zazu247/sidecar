"""
Outcome-calibrated orchestrator scoring + a CPU-distilled coherence student.

This module is the home of two optional upgrades to the Bayesian orchestrator
(``bayesian_multiagent.py``). Both stay **inert** unless a caller turns them on
(``BayesianTransitionModel(calibrated_scoring=True)`` or the environment switch
``EMOMAS_CALIBRATED_SCORING=1``), because they change the paper's weighting math
and must default OFF (CLAUDE.md §2 keeps the EmoMAS framing intact).

Everything here is **negotiation-only and on-device**, consistent with the
defensive scope guardrail (CLAUDE.md §0): the only signals it reads are the ones
EmoMAS already computes locally — the operational gap ``g_t = 1 - cos`` between
the scenario digest and the objective, the negotiation phase, and the emotion
history. There is no security tooling, no remote workers, and no
exploit/"winning path" harvesting of any kind. Where an upstream sketch referred
to attack-tooling telemetry (scanner facts, rate-limit/block flags), the inputs
below are the plain negotiation analogues: a *verified outcome / new finding*
flag and a *stall* count (consecutive turns where the gap stopped closing).

Pure NumPy on purpose: the self-tests run in a bare venv with no torch, no GPU
and no model server (see ``requirements-dev.txt``), and the student is meant to
run in well under a millisecond on CPU during quiet ring ticks.

Two pieces:

* ``CPUCoherenceStudent`` — a tiny 34 -> 64 (GELU) -> 7 MLP (~2.7k params) that
  distills the coherence model's per-emotion 7x3 score matrix
  (plausibility / appropriateness / strategic value) into a fast feature-
  conditioned distribution, trained online with a KL-divergence objective.
  Its predictive entropy gates whether a quiet tick may reuse the distilled
  estimate or must escalate back to the full coherence model.

* ``CalibratedScorer`` — replaces agreement-based specialist weighting with
  outcome-calibrated proper scoring: a bounded log-loss *micro* update on
  next-turn gap progress, and a discounted Brier *macro* update on the terminal
  manipulation-discounted reward, both with a weight floor so no specialist
  (game-theory / RL / coherence) is ever permanently zeroed out.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Emotion order is the EmoMAS code order used throughout bayesian_multiagent.py
# (Joy, Sadness, Anger, Fear, Surprise, Disgust, Neutral), so the student's
# output distribution and the teacher's 7x3 matrix line up index-for-index with
# the orchestrator's specialist distributions. No cross-mapping.
EMOTIONS: List[str] = ["J", "S", "A", "F", "Su", "D", "N"]
N_EMOTIONS = len(EMOTIONS)
EMOTION_TO_IDX: Dict[str, int] = {e: i for i, e in enumerate(EMOTIONS)}

# The four negotiation phases (q_state.PHASES).
PHASES: List[str] = ["early", "middle", "late", "crisis"]
PHASE_TO_IDX: Dict[str, int] = {p: i for i, p in enumerate(PHASES)}

# Feature vector layout (34 dims), all built from primitives already in RAM:
#   [0:7]   one-hot current agent emotion
#   [7:14]  incoming/opponent emotion distribution (one-hot of the detected
#           debtor emotion when only a label is known)
#   [14:18] one-hot phase
#   [18:24] 6 continuous: gap g_t, gap velocity dg, normalised round count,
#           delta_norm ||dz||, normalised consecutive-stall count, stall flag
#   [24:31] rolling 10-turn emotion-history histogram (normalised)
#   [31:34] top-3 cosine similarities to distilled skill prototypes (0 if unused)
FEATURE_DIM = 34
_ROUND_NORM = 20.0   # rounds are normalised against a typical max dialogue length
_STALL_NORM = 5.0    # consecutive-stall count normalised against a small cap

_SPECIALISTS: Tuple[str, ...] = ("gt", "rl", "coherence")


# --------------------------------------------------------------------------- #
# Feature construction
# --------------------------------------------------------------------------- #
def _one_hot(idx: Optional[int], size: int) -> np.ndarray:
    v = np.zeros(size, dtype=np.float32)
    if idx is not None and 0 <= idx < size:
        v[idx] = 1.0
    return v


def build_feature_vector(
    current_emotion: str,
    debtor_emotion: str,
    phase: str,
    round_number: int,
    gap: float,
    gap_velocity: float,
    delta_norm: float,
    stall_count: int,
    stall_flag: bool,
    emotion_history: Sequence[str],
    *,
    opponent_distribution: Optional[Sequence[float]] = None,
    skill_similarities: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Assemble the 34-dim CPU feature vector from negotiation primitives.

    ``opponent_distribution`` may carry a soft 7-dim read of the counterpart's
    emotion; when ``None`` a one-hot of the detected label is used.
    ``skill_similarities`` are the top-3 cosine similarities to distilled skill
    prototypes; ``None`` leaves them zero (the student simply learns without
    that cue).
    """
    cur = _one_hot(EMOTION_TO_IDX.get(current_emotion), N_EMOTIONS)

    if opponent_distribution is not None:
        opp = np.asarray(opponent_distribution, dtype=np.float32).ravel()
        if opp.shape[0] != N_EMOTIONS:
            opp = _one_hot(EMOTION_TO_IDX.get(debtor_emotion), N_EMOTIONS)
    else:
        opp = _one_hot(EMOTION_TO_IDX.get(debtor_emotion), N_EMOTIONS)

    ph = _one_hot(PHASE_TO_IDX.get(phase), len(PHASES))

    cont = np.array(
        [
            float(gap),
            float(gap_velocity),
            min(max(float(round_number), 0.0) / _ROUND_NORM, 1.0),
            float(delta_norm),
            min(max(float(stall_count), 0.0) / _STALL_NORM, 1.0),
            1.0 if stall_flag else 0.0,
        ],
        dtype=np.float32,
    )

    hist = np.zeros(N_EMOTIONS, dtype=np.float32)
    recent = list(emotion_history)[-10:]
    for e in recent:
        i = EMOTION_TO_IDX.get(e)
        if i is not None:
            hist[i] += 1.0
    if hist.sum() > 0:
        hist /= hist.sum()

    sims = np.zeros(3, dtype=np.float32)
    if skill_similarities is not None:
        s = np.asarray(skill_similarities, dtype=np.float32).ravel()[:3]
        sims[: s.shape[0]] = s

    vec = np.concatenate([cur, opp, ph, cont, hist, sims]).astype(np.float32)
    assert vec.shape[0] == FEATURE_DIM, vec.shape
    return vec


# --------------------------------------------------------------------------- #
# CPU student (NumPy MLP distilling the coherence 7x3 matrix)
# --------------------------------------------------------------------------- #
def _gelu(x: np.ndarray) -> np.ndarray:
    # tanh approximation of GELU (matches torch.nn.GELU(approximate="tanh")).
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x**3)))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = 0.7978845608028654
    inner = c * (x + 0.044715 * x**3)
    t = np.tanh(inner)
    dinner = c * (1.0 + 3.0 * 0.044715 * x**2)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * dinner


def _softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def teacher_probs_from_matrix(matrix_7x3: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """Collapse the coherence 7x3 matrix (plausibility, appropriateness,
    strategic value) to a 7-way teacher distribution: mean the three criteria
    per emotion, then softmax at ``tau``."""
    m = np.asarray(matrix_7x3, dtype=np.float32).reshape(N_EMOTIONS, -1)
    scores = m.mean(axis=1) / max(tau, 1e-6)
    return _softmax(scores).astype(np.float32)


class CPUCoherenceStudent:
    """Sub-millisecond NumPy MLP distilling the coherence model's 7x3 matrix.

    Architecture: ``in_dim -> hidden (GELU) -> N_EMOTIONS`` logits, softmax to a
    distribution. Trained online with Adam on a KL-divergence objective against
    stored teacher distributions. Deterministic given ``seed`` so the self-tests
    are reproducible.
    """

    def __init__(
        self,
        in_dim: int = FEATURE_DIM,
        hidden_dim: int = 64,
        num_emotions: int = N_EMOTIONS,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        max_buf: int = 2000,
        seed: Optional[int] = 0,
    ):
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_emotions = num_emotions
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_buf = max_buf
        rng = np.random.default_rng(seed)
        # He-ish init for the GELU layer, small init for the output layer.
        self.W1 = (rng.standard_normal((in_dim, hidden_dim)) * math.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = (rng.standard_normal((hidden_dim, num_emotions)) * math.sqrt(1.0 / hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(num_emotions, dtype=np.float32)
        self._adam = {k: [np.zeros_like(v), np.zeros_like(v), 0]
                      for k, v in self._params().items()}
        self.teacher_x: List[np.ndarray] = []
        self.teacher_y: List[np.ndarray] = []
        self.is_warm = False
        self._rng = rng

    # -- params -----------------------------------------------------------
    def _params(self) -> Dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    # -- forward ----------------------------------------------------------
    def _forward(self, X: np.ndarray):
        z1 = X @ self.W1 + self.b1
        h = _gelu(z1)
        logits = h @ self.W2 + self.b2
        probs = _softmax(logits, axis=-1)
        return z1, h, logits, probs

    def predict(self, x: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return (probs over 7 emotions, predictive entropy in nats)."""
        X = np.asarray(x, dtype=np.float32).reshape(1, -1)
        _, _, _, probs = self._forward(X)
        p = probs[0]
        entropy = float(-np.sum(p * np.log(np.clip(p, 1e-8, 1.0))))
        return p.astype(np.float32), entropy

    # -- online distillation ---------------------------------------------
    def record_teacher(self, x: np.ndarray, matrix_7x3: np.ndarray,
                       fit_every: int = 8, min_samples: int = 16) -> None:
        """Store one (feature, teacher-distribution) pair and periodically fit."""
        y = teacher_probs_from_matrix(matrix_7x3)
        self.teacher_x.append(np.asarray(x, dtype=np.float32).ravel())
        self.teacher_y.append(y)
        if len(self.teacher_x) > self.max_buf:
            self.teacher_x.pop(0)
            self.teacher_y.pop(0)
        if len(self.teacher_x) >= min_samples and len(self.teacher_x) % fit_every == 0:
            self.fit(steps=20)

    def fit(self, steps: int = 20, batch_size: int = 64) -> float:
        """Run a few Adam steps of KL(teacher || student). Returns last loss."""
        n = len(self.teacher_x)
        if n == 0:
            return 0.0
        X_all = np.stack(self.teacher_x)
        Y_all = np.stack(self.teacher_y)
        loss = 0.0
        for _ in range(steps):
            m = min(n, batch_size)
            idx = self._rng.choice(n, size=m, replace=False)
            X, Y = X_all[idx], Y_all[idx]
            z1, h, _, probs = self._forward(X)
            # KL(Y || P) gradient w.r.t. logits is (P - Y) / batch.
            dlogits = (probs - Y) / m
            gW2 = h.T @ dlogits
            gb2 = dlogits.sum(axis=0)
            dh = dlogits @ self.W2.T
            dz1 = dh * _gelu_grad(z1)
            gW1 = X.T @ dz1
            gb1 = dz1.sum(axis=0)
            self._adam_step({"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2})
            loss = float(np.sum(Y * (np.log(np.clip(Y, 1e-8, 1.0)) -
                                     np.log(np.clip(probs, 1e-8, 1.0)))) / m)
        self.is_warm = True
        return loss

    def _adam_step(self, grads: Dict[str, np.ndarray],
                   beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        params = self._params()
        for k, g in grads.items():
            if self.weight_decay and k.startswith("W"):
                g = g + self.weight_decay * params[k]
            m, v, t = self._adam[k]
            t += 1
            m[:] = beta1 * m + (1 - beta1) * g
            v[:] = beta2 * v + (1 - beta2) * (g * g)
            m_hat = m / (1 - beta1**t)
            v_hat = v / (1 - beta2**t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
            self._adam[k][2] = t

    # -- persistence (serialise into postgres_<node> emomas_policy_state) --
    def state_dict(self) -> Dict[str, object]:
        return {
            "in_dim": self.in_dim,
            "hidden_dim": self.hidden_dim,
            "num_emotions": self.num_emotions,
            "W1": self.W1.tolist(), "b1": self.b1.tolist(),
            "W2": self.W2.tolist(), "b2": self.b2.tolist(),
            "is_warm": self.is_warm,
            # The teacher buffer and Adam moments too, so distillation resumes
            # across matches: a match has only a few turns, and fit() needs
            # min_samples pairs in the buffer before the student can warm up.
            "teacher_x": [np.round(x, 5).tolist() for x in self.teacher_x],
            "teacher_y": [np.round(y, 6).tolist() for y in self.teacher_y],
            "adam": {k: {"m": m.tolist(), "v": v.tolist(), "t": int(t)}
                     for k, (m, v, t) in self._adam.items()},
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.W1 = np.asarray(state["W1"], dtype=np.float32)
        self.b1 = np.asarray(state["b1"], dtype=np.float32)
        self.W2 = np.asarray(state["W2"], dtype=np.float32)
        self.b2 = np.asarray(state["b2"], dtype=np.float32)
        self.is_warm = bool(state.get("is_warm", False))
        self._adam = {k: [np.zeros_like(v), np.zeros_like(v), 0]
                      for k, v in self._params().items()}
        for k, mv in (state.get("adam") or {}).items():
            if k in self._adam and isinstance(mv, dict):
                self._adam[k] = [np.asarray(mv["m"], dtype=np.float32),
                                 np.asarray(mv["v"], dtype=np.float32), int(mv.get("t", 0))]
        xs, ys = state.get("teacher_x") or [], state.get("teacher_y") or []
        n = min(len(xs), len(ys), self.max_buf)
        self.teacher_x = [np.asarray(x, dtype=np.float32) for x in xs[len(xs) - n:]]
        self.teacher_y = [np.asarray(y, dtype=np.float32) for y in ys[len(ys) - n:]]


# --------------------------------------------------------------------------- #
# Calibrated proper-scoring orchestrator weights
# --------------------------------------------------------------------------- #
class CalibratedScorer:
    """Outcome-calibrated specialist weights for {gt, rl, coherence}.

    Replaces agreement-based micro-updates (which let the game-theory and RL
    specialists reinforce each other on quiet ticks) with proper scoring against
    what actually happened next:

    * ``micro_update`` — bounded log-loss on next-turn gap progress. A specialist
      that assigned high probability to the played emotion gains weight when the
      gap then closed (or a verified outcome was logged), and loses weight when
      the negotiation stalled / the gap widened.
    * ``macro_update`` — a discounted Brier update along the winning trajectory
      on the terminal manipulation-discounted reward ``R_obj``.

    A weight floor ``w_min`` keeps every specialist alive; a staleness discount
    down-weights a coherence distribution that was cached across quiet ticks.
    """

    def __init__(self, eta_micro: float = 0.25, eta_macro: float = 0.6,
                 w_min: float = 0.08, kappa: float = 0.92, eps_floor: float = 1e-4,
                 student: Optional[CPUCoherenceStudent] = None):
        self.weights: Dict[str, float] = {k: 1.0 / len(_SPECIALISTS) for k in _SPECIALISTS}
        self.eta_micro = eta_micro
        self.eta_macro = eta_macro
        self.w_min = w_min
        self.kappa = kappa
        self.eps_floor = eps_floor
        self.student = student if student is not None else CPUCoherenceStudent()

    def _normalize(self) -> None:
        clipped = {k: max(v, self.w_min) for k, v in self.weights.items()}
        total = sum(clipped.values())
        self.weights = {k: v / total for k, v in clipped.items()}

    def weight(self, name: str) -> float:
        return self.weights.get(name, 1.0 / len(_SPECIALISTS))

    def staleness_factor(self, ticks_since_fresh: int) -> float:
        """kappa ** ticks, used to discount a cached coherence distribution."""
        return float(self.kappa ** max(0, int(ticks_since_fresh)))

    def should_escalate(self, x_vec: Optional[np.ndarray], *, delta_norm: float,
                        eps: float, phase_changed: bool, new_finding: bool,
                        max_entropy: float = 1.45) -> bool:
        """True => wake the full coherence model; False => the distilled student
        is confident enough to serve this quiet tick."""
        if phase_changed or new_finding or delta_norm >= eps or not self.student.is_warm:
            return True
        if x_vec is None:
            return True
        _, entropy = self.student.predict(x_vec)
        return entropy > max_entropy

    def micro_update(self, specialist_probs: Dict[str, np.ndarray],
                     chosen_idx: int, progress_sign: int) -> None:
        """progress_sign: +1 gap closed / verified outcome; -1 stalled or gap
        widened; 0 no signal (skip)."""
        if progress_sign == 0:
            return
        for name in self.weights:
            probs = specialist_probs.get(name)
            if probs is None:
                continue
            p = float(np.clip(probs[chosen_idx], self.eps_floor, 1.0 - self.eps_floor))
            ll = math.log(p) if progress_sign > 0 else math.log(1.0 - p)
            self.weights[name] *= math.exp(self.eta_micro * ll)
        self._normalize()

    def macro_update(self, trajectory: List[Dict[str, object]], r_obj: float,
                     gamma: float = 0.9) -> None:
        """Discounted Brier update along the trajectory on terminal reward.

        Each trajectory step is ``{"specialist_probs": {name: 7-vec},
        "chosen_idx": int}``; the most recent step is last.
        """
        if not trajectory:
            return
        uniform = 1.0 / N_EMOTIONS
        for name in self.weights:
            credit = 0.0
            for k, step in enumerate(reversed(trajectory)):
                probs = step.get("specialist_probs", {}).get(name)
                if probs is None:
                    continue
                p = float(probs[int(step["chosen_idx"])])
                credit += (gamma ** k) * (p - uniform)
            self.weights[name] *= math.exp(self.eta_macro * float(r_obj) * credit)
        self._normalize()

    # -- persistence ------------------------------------------------------
    def state_dict(self) -> Dict[str, object]:
        return {"weights": dict(self.weights), "student": self.student.state_dict()}

    def load_state_dict(self, state: Dict[str, object]) -> None:
        w = state.get("weights")
        if isinstance(w, dict):
            self.weights = {k: float(w.get(k, 1.0 / len(_SPECIALISTS))) for k in _SPECIALISTS}
            self._normalize()
        s = state.get("student")
        if isinstance(s, dict):
            self.student.load_state_dict(s)


def calibration_enabled(explicit: Optional[bool] = None) -> bool:
    """Resolve the default-OFF switch: explicit arg wins, else the env flag
    ``EMOMAS_CALIBRATED_SCORING`` (1/true/yes/on), else False."""
    if explicit is not None:
        return bool(explicit)
    return os.environ.get("EMOMAS_CALIBRATED_SCORING", "").strip().lower() in {"1", "true", "yes", "on"}
