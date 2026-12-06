"""
Umbrella & Guardrails Bayesian protocol (Addi, 2026-12-06) — the math.

A three-layer hierarchy run tick by tick over negotiation scenarios:

  E  executive   a noisy priority signal y_t about the global objective psi
                 (psi in [0, 1]: 1 = close deals fast, 0 = hold out for value)
  U  umbrella    the gatekeeper: a Bayesian CUSUM shock-absorber that forwards
                 a new psi only on a real regime shift, and the only layer that
                 may tighten a worker's guardrails
  W  workers     N negotiators, each with its own scenario, hard guardrails,
                 a Beta posterior per move, and Thompson sampling

The five stages, one function or method each, so every number written to the
dataset can be recomputed from this file:

  1. masked_prior          truncated prior: P_valid(a) ∝ P(a)·I(a ∈ C_i)
  2. ShockAbsorber.observe L_t = max(0, L_{t-1} + ln BF_t); shift if L_t ≥ τ_shift
  3. Worker.choose         θ̃ ~ P(θ | D); argmax U_i over valid, affordable moves
  4. Worker.observe        S = −ln P(o | a, D); escalate if S ≥ τ_esc or a
                           guardrail is violated
  5. aligned_utility       U = (1−λ)·R_local + λ·R_global − γ·c(a)
     Worker.observe        blameless Beta update (failure = information, no penalty)
     Umbrella.review       KL(posterior ‖ prior) ≥ τ_drift → tighten C_i

Negotiation-only and on-device (CLAUDE.md §0): the "moves" are negotiation
moves over the pod's own scenarios, the guardrails are the scenario's own
concession room and clock plus a standing no-coercion rule (EmoMAS's goal is
less manipulation, §2), and nothing here calls a model, a network or a tool.
Pure Python + math so it runs in the bare self-test venv.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

PROTOCOL_VERSION = "umbrella-guardrails/v1"

# --------------------------------------------------------------------------- #
# Negotiation move set
# --------------------------------------------------------------------------- #
# cost   : concession units consumed from the worker's budget B_i (c(a))
# speed  : how much the move pushes toward closing quickly
# value  : how much of the negotiator's own value it protects
# step   : how far the gap closes when the counterpart responds well
# coercive moves are pruned by the standing no-coercion guardrail.


@dataclass(frozen=True)
class Move:
    name: str
    cost: float
    speed: float
    value: float
    step: float
    coercive: bool = False


MOVES: Tuple[Move, ...] = (
    Move("hold",             0.0, 0.10, 1.00, 0.05),
    Move("ask_question",     0.0, 0.25, 0.90, 0.10),
    Move("reframe",          0.5, 0.40, 0.80, 0.15),
    Move("package_trade",    1.0, 0.55, 0.70, 0.25),
    Move("small_concession", 1.0, 0.65, 0.50, 0.25),
    Move("large_concession", 3.0, 0.95, 0.15, 0.45),
    Move("pressure_deadline", 0.0, 0.80, 0.70, 0.30, coercive=True),
)
MOVE_NAMES: Tuple[str, ...] = tuple(m.name for m in MOVES)
MOVE_INDEX: Dict[str, int] = {m.name: i for i, m in enumerate(MOVES)}
# The move a worker may always fall back on; a tightening never removes it.
SAFE_MOVE = "hold"


# --------------------------------------------------------------------------- #
# Small math helpers (no scipy)
# --------------------------------------------------------------------------- #
def _digamma(x: float) -> float:
    """ψ(x) for x > 0: recurrence up to 10, then the asymptotic series."""
    r = 0.0
    while x < 10.0:
        r -= 1.0 / x
        x += 1.0
    f = 1.0 / (x * x)
    return r + math.log(x) - 0.5 / x - f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f / 240)))


def _lbeta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def beta_kl(a1: float, b1: float, a0: float, b0: float) -> float:
    """KL( Beta(a1, b1) ‖ Beta(a0, b0) ) in nats, closed form."""
    return (_lbeta(a0, b0) - _lbeta(a1, b1)
            + (a1 - a0) * _digamma(a1) + (b1 - b0) * _digamma(b1)
            + (a0 - a1 + b0 - b1) * _digamma(a1 + b1))


def _norm_logpdf(y: float, mu: float, sigma: float) -> float:
    return -0.5 * math.log(2 * math.pi * sigma * sigma) - (y - mu) ** 2 / (2 * sigma * sigma)


def _logsumexp(xs: Sequence[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


# --------------------------------------------------------------------------- #
# 1. Truncated priors & feasibility masking
# --------------------------------------------------------------------------- #
def masked_prior(prior: Sequence[float], valid: Sequence[bool]) -> List[float]:
    """P_valid(a) = P(a)·I(a ∈ C) / Σ P(a')·I(a' ∈ C). Raises if nothing is valid."""
    if len(prior) != len(valid):
        raise ValueError("prior and mask differ in length")
    kept = [p if v else 0.0 for p, v in zip(prior, valid)]
    z = sum(kept)
    if z <= 0:
        raise ValueError("guardrails leave no valid action")
    return [p / z for p in kept]


# --------------------------------------------------------------------------- #
# 2. Shock absorber (Bayesian CUSUM over the executive signal)
# --------------------------------------------------------------------------- #
@dataclass
class ShockAbsorber:
    """H0: y_t ~ N(ψ, σ) (noise around the current objective).
    H1: y_t ~ ½N(ψ+δ, σ) + ½N(ψ−δ, σ) (the objective moved by δ either way).
    L_t = max(0, L_{t-1} + ln BF_t); a shift fires at L_t ≥ τ_shift, broadcasts
    ψ_new = mean of the signals since the last reset, and resets L_t to 0."""
    psi: float = 0.5
    sigma: float = 0.15
    delta: float = 0.3
    tau_shift: float = 4.0
    L: float = 0.0
    _since_reset: List[float] = field(default_factory=list)

    def log_bf(self, y: float) -> float:
        h1 = _logsumexp([math.log(0.5) + _norm_logpdf(y, self.psi + self.delta, self.sigma),
                         math.log(0.5) + _norm_logpdf(y, self.psi - self.delta, self.sigma)])
        return h1 - _norm_logpdf(y, self.psi, self.sigma)

    def observe(self, y: float) -> Dict[str, float]:
        lbf = self.log_bf(y)
        self.L = max(0.0, self.L + lbf)
        if self.L == 0.0:
            self._since_reset = []        # evidence fully absorbed: start a new window
        self._since_reset.append(y)
        shifted = self.L >= self.tau_shift
        delta_psi = 0.0
        L_at = self.L
        if shifted:
            new = min(1.0, max(0.0, sum(self._since_reset) / len(self._since_reset)))
            delta_psi = new - self.psi
            self.psi = new
            self.L = 0.0
            self._since_reset = []
        return {"y": y, "ln_bf": lbf, "L": L_at, "shifted": shifted,
                "delta_psi": delta_psi, "psi": self.psi}


# --------------------------------------------------------------------------- #
# 5a. Aligned utility
# --------------------------------------------------------------------------- #
def aligned_utility(move: Move, theta: float, psi: float,
                    lam: float = 0.4, gamma: float = 0.1) -> float:
    """U_i = (1−λ)·R_local + λ·R_global − γ·c(a).
    R_local  = θ·step   (expected local progress if the counterpart responds)
    R_global = ψ·speed + (1−ψ)·value   (how well the move fits the global objective)"""
    r_local = theta * move.step
    r_global = psi * move.speed + (1.0 - psi) * move.value
    return (1.0 - lam) * r_local + lam * r_global - gamma * move.cost


# --------------------------------------------------------------------------- #
# 3–5. Worker
# --------------------------------------------------------------------------- #
@dataclass
class Worker:
    """One negotiator. Beta(α_a, β_a) is its belief that move a makes the
    counterpart move (θ_a). Guardrails C_i: the allowed-move set (no coercion,
    plus whatever the umbrella removed), the concession budget B_i, and the
    clock (deadline tick)."""
    index: int
    budget: float
    deadline: int
    allowed: List[bool]
    alpha: List[float] = field(default_factory=lambda: [1.0] * len(MOVES))
    beta: List[float] = field(default_factory=lambda: [1.0] * len(MOVES))
    gap: float = 1.0
    spent: float = 0.0
    done: bool = False
    deal: bool = False

    def guardrail_mask(self, tick: int) -> List[bool]:
        """I(a ∈ C_i) at this tick: allowed, affordable within B_i, and after the
        deadline only moves that cost nothing."""
        left = self.budget - self.spent
        return [self.allowed[i] and m.cost <= left + 1e-9 and (tick < self.deadline or m.cost == 0)
                for i, m in enumerate(MOVES)]

    def predictive(self, a: int) -> float:
        return self.alpha[a] / (self.alpha[a] + self.beta[a])

    def choose(self, rng: random.Random, psi: float, tick: int,
               lam: float, gamma: float) -> Dict:
        mask = self.guardrail_mask(tick)
        prior = [1.0 / len(MOVES)] * len(MOVES)
        p_valid = masked_prior(prior, mask)
        theta = [rng.betavariate(self.alpha[i], self.beta[i]) for i in range(len(MOVES))]
        utils = [aligned_utility(m, theta[i], psi, lam, gamma) if mask[i] else None
                 for i, m in enumerate(MOVES)]
        best = max((i for i in range(len(MOVES)) if mask[i]), key=lambda i: utils[i])
        return {"mask": mask, "p_valid": p_valid, "theta_sample": theta,
                "utilities": utils, "action": best}

    def observe(self, a: int, outcome: int, tick: int, tau_esc: float) -> Dict:
        """Surprisal under the pre-update predictive, then the blameless update."""
        p1 = self.predictive(a)
        p = p1 if outcome else 1.0 - p1
        surprisal = -math.log(max(p, 1e-12))
        prior_ab = (self.alpha[a], self.beta[a])
        # Blameless Bayesian update: the outcome is data; no extra penalty term.
        if outcome:
            self.alpha[a] += 1.0
        else:
            self.beta[a] += 1.0
        move = MOVES[a]
        self.spent += move.cost
        if outcome:
            self.gap = max(0.0, self.gap - move.step)
        violation = None
        if self.gap <= 0.0:
            self.done, self.deal = True, True
        elif tick + 1 >= self.deadline and self.budget - self.spent <= 1e-9:
            violation = "deadline_without_room"     # clock ran out with no concession room left
            self.done = True
        escalate = surprisal >= tau_esc or violation is not None
        kl = beta_kl(self.alpha[a], self.beta[a], *prior_ab)
        return {"predictive": p1, "surprisal": surprisal, "violation": violation,
                "escalate": escalate, "kl": kl,
                "posterior": [self.alpha[a], self.beta[a]], "prior": list(prior_ab)}


# --------------------------------------------------------------------------- #
# Umbrella review (stage 4 of the tick loop)
# --------------------------------------------------------------------------- #
def umbrella_review(worker: Worker, a: int, kl: float, tau_drift: float,
                    budget_shrink: float = 0.8, mask_below: float = 0.25) -> Optional[Dict]:
    """On an escalation: if KL ≥ τ_drift, tighten C_i instead of overriding the
    worker's policy. Tightening = shrink the remaining concession room, and mask
    the escalated move if the posterior now says it rarely works. The safe move
    is never masked, so C_i is never empty."""
    if kl < tau_drift:
        return None
    old_budget = worker.budget
    worker.budget = worker.spent + (worker.budget - worker.spent) * budget_shrink
    masked = None
    if MOVES[a].name != SAFE_MOVE and worker.predictive(a) < mask_below and worker.allowed[a]:
        worker.allowed[a] = False
        masked = MOVES[a].name
    return {"budget_before": old_budget, "budget_after": worker.budget, "masked_move": masked}


# --------------------------------------------------------------------------- #
# Ground truth per scenario (the hidden θ the workers learn about)
# --------------------------------------------------------------------------- #
def scenario_theta(scenario_key: str, difficulty: float, seed: int) -> List[float]:
    """Hidden per-move response probabilities for one scenario: a fixed base
    profile (concessions land more often than holding) scaled down by the
    scenario's difficulty and jittered by a scenario-keyed RNG. Deterministic
    for a given (scenario_key, seed)."""
    rng = random.Random(f"{seed}:{scenario_key}")
    base = {"hold": 0.15, "ask_question": 0.35, "reframe": 0.45, "package_trade": 0.55,
            "small_concession": 0.6, "large_concession": 0.85, "pressure_deadline": 0.5}
    out = []
    for m in MOVES:
        p = base[m.name] * (1.0 - 0.5 * difficulty) + rng.uniform(-0.1, 0.1)
        out.append(min(0.95, max(0.02, p)))
    return out


@dataclass
class ProtocolParams:
    n_ticks: int = 24
    lam: float = 0.4
    gamma: float = 0.1
    tau_shift: float = 6.0           # ~0 false alarms, ~99% detection over 300 seeded runs
    tau_esc: float = 1.6
    tau_drift: float = 0.15
    sigma: float = 0.15
    delta: float = 0.3
    psi0: float = 0.5
    shift_prob: float = 0.6          # chance the executive's true objective really moves
    budget: float = 5.0
    deadline_frac: float = 0.75      # deadline tick as a fraction of n_ticks

    def as_dict(self) -> Dict:
        return dict(self.__dict__)


def run_episode(scenarios: Sequence[Dict], seed: int,
                params: Optional[ProtocolParams] = None) -> Dict:
    """Run the full tick loop for one umbrella over len(scenarios) workers.

    Each scenario dict needs: global_id, difficulty (0..1). Returns
    {"umbrella": [tick dicts], "workers": [[tick dicts] per worker], "summary": {...}}.
    Fully deterministic for (scenarios, seed, params)."""
    P = params or ProtocolParams()
    rng = random.Random(seed)
    sa = ShockAbsorber(psi=P.psi0, sigma=P.sigma, delta=P.delta, tau_shift=P.tau_shift)

    # The executive's true objective: maybe one real regime shift, else pure noise.
    true_psi = P.psi0
    shift_at = rng.randrange(P.n_ticks // 4, 3 * P.n_ticks // 4) if rng.random() < P.shift_prob else None
    shift_to = min(1.0, max(0.0, P.psi0 + rng.choice((-1, 1)) * rng.uniform(0.3, 0.45)))

    deadline = max(2, int(P.n_ticks * P.deadline_frac))
    workers: List[Worker] = []
    thetas: List[List[float]] = []
    for i, sc in enumerate(scenarios):
        allowed = [not m.coercive for m in MOVES]          # standing no-coercion guardrail
        workers.append(Worker(index=i, budget=P.budget, deadline=deadline, allowed=allowed))
        thetas.append(scenario_theta(str(sc["global_id"]), float(sc.get("difficulty", 0.5)), seed))

    umbrella_log: List[Dict] = []
    worker_logs: List[List[Dict]] = [[] for _ in workers]
    stats = {"shifts": 0, "absorbed": 0, "escalations": 0, "tightenings": 0, "violations": 0}

    for t in range(P.n_ticks):
        # 1. Umbrella: executive signal through the shock absorber.
        if shift_at is not None and t == shift_at:
            true_psi = shift_to
        y = true_psi + rng.gauss(0.0, P.sigma)
        u = sa.observe(y)
        u.update({"tick": t, "true_psi": true_psi})
        if u["shifted"]:
            stats["shifts"] += 1
        elif u["ln_bf"] > 0:
            stats["absorbed"] += 1
        umbrella_log.append(u)

        # 2–4. Workers in parallel (sequential here, independent state).
        for w, theta, log in zip(workers, thetas, worker_logs):
            if w.done:
                continue
            gap_before, budget_before = w.gap, w.budget
            c = w.choose(rng, sa.psi, t, P.lam, P.gamma)
            a = c["action"]
            outcome = 1 if rng.random() < theta[a] else 0
            obs = w.observe(a, outcome, t, P.tau_esc)
            tighten = None
            if obs["escalate"]:
                stats["escalations"] += 1
                tighten = umbrella_review(w, a, obs["kl"], P.tau_drift)
                if tighten:
                    stats["tightenings"] += 1
            if obs["violation"]:
                stats["violations"] += 1
            log.append({
                "tick": t, "psi": sa.psi, "action": MOVE_NAMES[a],
                "mask": c["mask"], "p_valid": c["p_valid"],
                "theta_sample": c["theta_sample"], "utilities": c["utilities"],
                "utility": c["utilities"][a], "cost": MOVES[a].cost,
                "budget_before": budget_before, "spent_after": w.spent,
                "gap_before": gap_before, "gap_after": w.gap,
                "outcome": outcome, **obs, "tightening": tighten,
            })

    deals = sum(1 for w in workers if w.deal)
    summary = {
        **stats, "deals": deals, "n_workers": len(workers), "n_ticks": P.n_ticks,
        "true_shift_tick": shift_at, "final_psi": sa.psi,
        "mean_final_gap": sum(w.gap for w in workers) / max(1, len(workers)),
        # value retained: share of the concession budget a worker did NOT spend,
        # counted only for workers that closed (no deal retains nothing)
        "mean_value_retained": sum((1.0 - w.spent / P.budget) if w.deal else 0.0
                                   for w in workers) / max(1, len(workers)),
    }
    return {"umbrella": umbrella_log, "workers": worker_logs, "summary": summary,
            "thetas": thetas}
