"""
The paper's tabular Q-learning agent (EmoMAS §3.2, CLAUDE.md §4), shared by
`bayesian_multiagent.OnlineRLTransitionModel` (the RL agent inside EmoMAS) and
`rl_agents.QLearningEmotionModel` (the standalone Q-learning baseline).

State  s = <e_c, e_d, phi, g>
        e_c  creditor's current emotion  (7)
        e_d  debtor's detected emotion   (7)
        phi  phase: early|middle|late|crisis (4)
        g    gap: small|large            (2)      -> 7*7*4*2 = 392 states
Action a = next creditor emotion (7)
Q init N(0, 0.01); alpha = 0.1, gamma = 0.9; softmax policy, tau = 0.1.
Learning: per-turn TD(0) over the whole episode, terminal reward only
          R = 1 + clip(O_i, -1, 1) on agreement (O_i from dataset.utility),
          R = -0.5 on breakdown.
"""

import itertools
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

EMOTIONS: List[str] = ['J', 'S', 'A', 'F', 'Su', 'D', 'N']
EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}
PHASES: List[str] = ['early', 'middle', 'late', 'crisis']
GAPS: List[str] = ['small', 'large']
N_STATES = len(EMOTIONS) * len(EMOTIONS) * len(PHASES) * len(GAPS)    # 392

ALPHA, GAMMA, TAU, Q_INIT_STD = 0.1, 0.9, 0.1, 0.01
FAILURE_REWARD = -0.5

# Crisis (Appendix C): >= K of the debtor's last N emotions are negative, or
# the offer gap widened on each of the last 2 turns.
NEGATIVE_EMOTIONS = frozenset({'S', 'A', 'F', 'D'})
CRISIS_WINDOW, CRISIS_K = 3, 2

# The baseline models speak in names; EmoMAS speaks in codes.
NAME_TO_CODE = {
    'happy': 'J', 'joy': 'J', 'sad': 'S', 'sadness': 'S', 'angry': 'A', 'anger': 'A',
    'fear': 'F', 'surprising': 'Su', 'surprise': 'Su', 'disgust': 'D', 'neutral': 'N',
}


def to_code(emotion: Optional[str]) -> str:
    if emotion in EMOTION_TO_IDX:
        return emotion
    return NAME_TO_CODE.get(str(emotion or '').strip().lower(), 'N')


def phase_for(round_number: int, crisis: bool = False) -> str:
    """Rounds 1-3 early, 4-8 middle, later late; crisis overrides once detected."""
    if crisis:
        return 'crisis'
    if round_number <= 3:
        return 'early'
    if round_number <= 8:
        return 'middle'
    return 'late'


def is_crisis(debtor_emotions: Sequence[str], gaps: Sequence[float] = ()) -> bool:
    recent = [to_code(e) for e in list(debtor_emotions)[-CRISIS_WINDOW:]]
    if len(recent) == CRISIS_WINDOW and sum(e in NEGATIVE_EMOTIONS for e in recent) >= CRISIS_K:
        return True
    g = [float(x) for x in list(gaps)[-3:] if x is not None]
    return len(g) == 3 and g[0] < g[1] < g[2]


def state_key(creditor: str, debtor: str, phase: str, gap_large: bool) -> str:
    if phase not in PHASES:
        raise ValueError(f"unknown phase {phase!r}")
    return f"{to_code(creditor)}|{to_code(debtor)}|{phase}|{'large' if gap_large else 'small'}"


def all_state_keys() -> List[str]:
    return [f"{c}|{d}|{p}|{g}" for c, d, p, g in itertools.product(EMOTIONS, EMOTIONS, PHASES, GAPS)]


def softmax(q: np.ndarray, tau: float = TAU) -> np.ndarray:
    z = (np.asarray(q, dtype=float) - np.max(q)) / tau
    e = np.exp(z)
    return e / e.sum()


def terminal_reward(success: bool, target: Optional[float], achieved: Optional[float],
                    direction: str = 'lower_is_better') -> float:
    if not success:
        return FAILURE_REWARD
    if target is None or achieved is None or not target:
        return 1.0
    from dataset.utility import compute_utility
    return 1.0 + float(np.clip(compute_utility(float(target), float(achieved), direction), -1.0, 1.0))


class TabularQ:
    """Q(s, a) over the 392 states, lazily initialised N(0, Q_INIT_STD)."""

    def __init__(self, alpha: float = ALPHA, gamma: float = GAMMA, tau: float = TAU,
                 seed: Optional[int] = None):
        self.alpha, self.gamma, self.tau = alpha, gamma, tau
        self.rng = np.random.default_rng(seed)
        self.q: Dict[str, np.ndarray] = {}
        self.visits: Dict[str, int] = {}

    def values(self, key: str) -> np.ndarray:
        if key not in self.q:
            self.q[key] = self.rng.normal(0.0, Q_INIT_STD, len(EMOTIONS))
        return self.q[key]

    def policy(self, key: str) -> np.ndarray:
        return softmax(self.values(key), self.tau)

    def select(self, key: str) -> Tuple[str, float, np.ndarray]:
        p = self.policy(key)
        i = int(self.rng.choice(len(EMOTIONS), p=p))
        return EMOTIONS[i], float(p[i]), p

    def learn_episode(self, steps: Sequence[Tuple[str, str]], reward: float) -> List[float]:
        """steps = [(state_key, action_code), ...] in turn order; reward arrives after the
        last step. Backward sweep of Q-learning TD(0) updates, so one episode moves every
        visited (s, a), not only the last one. Returns the TD errors (last step first)."""
        errors = []
        for t in range(len(steps) - 1, -1, -1):
            key, action = steps[t]
            a = EMOTION_TO_IDX[to_code(action)]
            if t == len(steps) - 1:
                target = reward
            else:
                target = self.gamma * float(np.max(self.values(steps[t + 1][0])))
            q = self.values(key)
            err = target - q[a]
            q[a] += self.alpha * err
            self.visits[key] = self.visits.get(key, 0) + 1
            errors.append(float(err))
        return errors
