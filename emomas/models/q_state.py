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

Optional learning upgrades (LearningConfig, every one OFF by default, so the
defaults above are exactly the paper's):
  step_reward  dense per-turn reward r_t = w * (gamma * Phi(s_t+1) - Phi(s_t))
               - kappa * m_t, with the potential Phi(s) = -min(gap / |T|, cap)
               and Phi(terminal) = 0. The gap term is potential-based shaping
               (Ng et al. 1999), so it speeds credit assignment without changing
               the optimal policy; the manipulation term (m_t = that turn's line
               posterior) deliberately does, and only ever lowers reward.
  double_q     Double Q-learning (van Hasselt 2010): two tables, a coin picks
               which one each update moves, the other one evaluates its argmax.
               The policy reads the mean of both.
  gap_tiers=4  gap {near_win, narrowing, stalled, wide} instead of
               {small, large}: 7*7*4*4 = 784 states.
Set them in code (LearningConfig(...)) or with env vars, see from_env().
"""

import itertools
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

EMOTIONS: List[str] = ['J', 'S', 'A', 'F', 'Su', 'D', 'N']
EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}
PHASES: List[str] = ['early', 'middle', 'late', 'crisis']
GAPS: List[str] = ['small', 'large']
N_STATES = len(EMOTIONS) * len(EMOTIONS) * len(PHASES) * len(GAPS)    # 392
# Optional 4-tier gap (LearningConfig.gap_tiers = 4)
GAPS4: List[str] = ['near_win', 'narrowing', 'stalled', 'wide']
N_STATES4 = len(EMOTIONS) * len(EMOTIONS) * len(PHASES) * len(GAPS4)  # 784
NEAR_WIN_FRACTION = 0.10      # gap <= 10% of |target|: almost a deal
LARGE_GAP_FRACTION = 0.25     # same cut as llm/time_parse.gap_is_large
NARROWING_FRACTION = 0.02     # gap shrank by more than 2% of |target| since last turn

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


def state_key(creditor: str, debtor: str, phase: str, gap_large: bool,
              gap_tier: Optional[str] = None) -> str:
    """gap_tier (one of GAPS4) replaces the small/large bucket when given."""
    if phase not in PHASES:
        raise ValueError(f"unknown phase {phase!r}")
    if gap_tier is not None:
        if gap_tier not in GAPS4:
            raise ValueError(f"unknown gap tier {gap_tier!r}")
        gap = gap_tier
    else:
        gap = 'large' if gap_large else 'small'
    return f"{to_code(creditor)}|{to_code(debtor)}|{phase}|{gap}"


def all_state_keys(gap_tiers: int = 2) -> List[str]:
    gaps = GAPS4 if gap_tiers == 4 else GAPS
    return [f"{c}|{d}|{p}|{g}" for c, d, p, g in itertools.product(EMOTIONS, EMOTIONS, PHASES, gaps)]


def gap_tier(gap: float, target: Optional[float], prev_gap: Optional[float] = None,
             gap_large: Optional[bool] = None) -> str:
    """4-tier gap bucket, unit-free (fractions of |target|):
      near_win   gap <= 10% of |target|
      narrowing  otherwise, if the gap shrank by > 2% of |target| since last turn
      wide       otherwise, if gap > 25% of |target| (the paper's "large")
      stalled    otherwise
    Without a target, falls back to gap_large: wide / stalled. (The model puts a
    turn with no offer on one side yet, and no earlier gap, in stalled.)"""
    gap = abs(float(gap or 0.0))
    if not target:
        return 'wide' if (gap_large if gap_large is not None else gap > 0) else 'stalled'
    t = abs(float(target))
    if gap <= NEAR_WIN_FRACTION * t:
        return 'near_win'
    if prev_gap is not None and (abs(float(prev_gap)) - gap) > NARROWING_FRACTION * t:
        return 'narrowing'
    return 'wide' if gap > LARGE_GAP_FRACTION * t else 'stalled'


def _env_flag(env, name: str, default: bool) -> bool:
    v = env.get(name)
    if v is None or v.strip() == '':
        return default
    return v.strip().lower() in ('1', 'true', 'yes', 'on')


@dataclass(frozen=True)
class LearningConfig:
    """Switches for the learning upgrades. The defaults are the paper's maths."""
    step_reward: bool = False
    step_weight: float = 1.0          # w: scale of the potential-based gap term
    manip_penalty: float = 0.5        # kappa: per-turn cost per unit of line manipulation
    gap_cap: float = 3.0              # Phi(s) = -min(gap / |T|, gap_cap)
    double_q: bool = False
    gap_tiers: int = 2                # 2 (paper, 392 states) or 4 (784 states)

    def __post_init__(self):
        if self.gap_tiers not in (2, 4):
            raise ValueError(f"gap_tiers must be 2 or 4, got {self.gap_tiers!r}")
        if self.step_weight < 0 or self.manip_penalty < 0 or self.gap_cap <= 0:
            raise ValueError("step_weight and manip_penalty must be >= 0, gap_cap > 0")

    @property
    def is_paper(self) -> bool:
        return not self.step_reward and not self.double_q and self.gap_tiers == 2

    @property
    def n_states(self) -> int:
        return N_STATES4 if self.gap_tiers == 4 else N_STATES

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_env(cls, env: Optional[Dict[str, str]] = None) -> 'LearningConfig':
        """EMOMAS_STEP_REWARD, EMOMAS_DOUBLE_Q (1/0, true/false), EMOMAS_GAP_TIERS
        (2|4), EMOMAS_STEP_WEIGHT, EMOMAS_MANIP_PENALTY, EMOMAS_GAP_CAP. Unset = default."""
        env = os.environ if env is None else env
        d = cls()

        def num(name, default, typ=float):
            v = env.get(name)
            return default if v is None or str(v).strip() == '' else typ(v)

        return cls(step_reward=_env_flag(env, 'EMOMAS_STEP_REWARD', d.step_reward),
                   step_weight=num('EMOMAS_STEP_WEIGHT', d.step_weight),
                   manip_penalty=num('EMOMAS_MANIP_PENALTY', d.manip_penalty),
                   gap_cap=num('EMOMAS_GAP_CAP', d.gap_cap),
                   double_q=_env_flag(env, 'EMOMAS_DOUBLE_Q', d.double_q),
                   gap_tiers=num('EMOMAS_GAP_TIERS', d.gap_tiers, int))


def potentials(gaps: Sequence[Optional[float]], target: Optional[float],
               cap: float = 3.0) -> List[float]:
    """Phi(s_t) = -min(gap_t / |T|, cap) for each turn. An unknown gap (None: no
    offer on one side yet) takes the nearest known value (forward fill, then the
    first known one for the opening turns), so turns before any offer get no
    shaping. All unknown, or no target: all zero."""
    if not target:
        return [0.0] * len(gaps)
    t = abs(float(target))
    raw = [None if g is None else -min(abs(float(g)) / t, cap) for g in gaps]
    first = next((p for p in raw if p is not None), 0.0)
    out, last = [], first
    for p in raw:
        last = p if p is not None else last
        out.append(last)
    return out


def step_rewards(gaps: Sequence[Optional[float]], target: Optional[float],
                 manipulation: Optional[Sequence[float]] = None,
                 cfg: Optional[LearningConfig] = None, gamma: float = GAMMA) -> List[float]:
    """Per-turn reward for each step of an episode (len == len(gaps)):
    r_t = w * (gamma * Phi(s_t+1) - Phi(s_t)) - kappa * m_t, Phi(terminal) = 0.
    gaps[t] is the offer gap the agent saw when it acted at turn t; s_t+1 is the
    next turn's gap. The terminal reward is added on top by learn_episode."""
    cfg = cfg or LearningConfig(step_reward=True)
    n = len(gaps)
    phi = potentials(gaps, target, cfg.gap_cap) + [0.0]
    m = list(manipulation or [])
    out = []
    for t in range(n):
        r = cfg.step_weight * (gamma * phi[t + 1] - phi[t])
        mt = float(m[t]) if t < len(m) and m[t] is not None else 0.0
        out.append(r - cfg.manip_penalty * min(max(mt, 0.0), 1.0))
    return out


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
    """Q(s, a) over the 392 states, lazily initialised N(0, Q_INIT_STD).

    double=True keeps a second table q_b (Double Q-learning). The policy then
    reads (Q_A + Q_B) / 2 and each update moves one table, chosen by a fair coin,
    toward r + gamma * Q_other(s', argmax_a Q_this(s', a)). With double=False
    nothing about the single-table behaviour or its random stream changes."""

    def __init__(self, alpha: float = ALPHA, gamma: float = GAMMA, tau: float = TAU,
                 seed: Optional[int] = None, double: bool = False):
        self.alpha, self.gamma, self.tau = alpha, gamma, tau
        self.rng = np.random.default_rng(seed)
        self.double = bool(double)
        self.q: Dict[str, np.ndarray] = {}            # Q_A (the only table when double=False)
        self.q_b: Dict[str, np.ndarray] = {}          # Q_B, used only when double=True
        self.visits: Dict[str, int] = {}

    def _table(self, which: str) -> Dict[str, np.ndarray]:
        return self.q_b if which == 'b' else self.q

    def raw(self, key: str, which: str = 'a') -> np.ndarray:
        """One table's row, initialised on first touch. Q_B starts as a copy of Q_A
        so switching double on keeps what the single table had learned."""
        table = self._table(which)
        if key not in table:
            if which == 'b':
                table[key] = self.raw(key, 'a').copy()
            else:
                table[key] = self.rng.normal(0.0, Q_INIT_STD, len(EMOTIONS))
        return table[key]

    def values(self, key: str) -> np.ndarray:
        if not self.double:
            return self.raw(key, 'a')
        return 0.5 * (self.raw(key, 'a') + self.raw(key, 'b'))

    def policy(self, key: str) -> np.ndarray:
        return softmax(self.values(key), self.tau)

    def select(self, key: str) -> Tuple[str, float, np.ndarray]:
        p = self.policy(key)
        i = int(self.rng.choice(len(EMOTIONS), p=p))
        return EMOTIONS[i], float(p[i]), p

    def learn_episode(self, steps: Sequence[Tuple[str, str]], reward: float,
                      step_rewards: Optional[Sequence[float]] = None) -> List[float]:
        """steps = [(state_key, action_code), ...] in turn order; reward arrives after the
        last step. Backward sweep of Q-learning TD(0) updates, so one episode moves every
        visited (s, a), not only the last one. Returns the TD errors (last step first).

        step_rewards (optional, one per step) adds a per-turn reward r_t to each
        target: r_t + gamma * max Q(s_t+1), and r_T + reward at the last step.
        Omitted, every r_t is 0: the paper's terminal-only update."""
        n = len(steps)
        if step_rewards is not None and len(step_rewards) != n:
            raise ValueError(f"step_rewards has {len(step_rewards)} entries for {n} steps")
        errors = []
        for t in range(n - 1, -1, -1):
            key, action = steps[t]
            a = EMOTION_TO_IDX[to_code(action)]
            r_t = float(step_rewards[t]) if step_rewards is not None else 0.0
            if not self.double:
                if t == n - 1:
                    target = r_t + reward
                else:
                    target = r_t + self.gamma * float(np.max(self.values(steps[t + 1][0])))
                q = self.values(key)
            else:
                this, other = ('a', 'b') if self.rng.random() < 0.5 else ('b', 'a')
                if t == n - 1:
                    target = r_t + reward
                else:
                    nxt = steps[t + 1][0]
                    best = int(np.argmax(self.raw(nxt, this)))
                    target = r_t + self.gamma * float(self.raw(nxt, other)[best])
                q = self.raw(key, this)
            err = target - q[a]
            q[a] += self.alpha * err
            self.visits[key] = self.visits.get(key, 0) + 1
            errors.append(float(err))
        return errors
