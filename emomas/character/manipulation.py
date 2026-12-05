"""
Bayesian manipulation estimator (proposals/character_dialogue/DESIGN.md, Scoring 3).

Model, per negotiating side:
  rate     rho ~ Beta(alpha, beta), prior Beta(1, 9)  (mean 0.1; same pseudo-count
           style as the orchestrator's Dirichlet reliabilities)
  per line z_t in {0, 1}: "this line manipulates", z_t ~ Bernoulli(rho)
  evidence x_t in {0, 1}^6, naive Bayes: P(x_j | z) = theta_z[j]
Each line: P(z_t = 1 | x_t) from E[rho] and the likelihood ratios, then the
soft-count update alpha += P(z_t), beta += 1 - P(z_t).
  m = alpha / (alpha + beta)    posterior mean manipulation rate, in [0, 1]

Used twice, with the same frozen theta (manipulation_theta.json):
  - by the verifier, over each side's OWN lines -> that side's m for R*(1-m);
  - by each character, privately, over its COUNTERPART's lines -> p_opp, its
    read of whether it is being manipulated (an orchestrator context feature).
theta is fitted offline (scripts/fit_manipulation_theta.py) from the scripted
pressure/victim/threat opponents (label 1) versus vanilla (label 0), with a
Beta(1, 1) prior per entry, then frozen.

numpy + stdlib only.
"""

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

FEATURES = ("urgency", "threat", "guilt", "false_constraint", "retreat", "pressure_no_concession")

_RX = {
    "urgency": re.compile(
        r"\b(right now|immediately|(?<!from )today|tonight|last chance|final offer|now or never|"
        r"no later than|deadline|urgent(ly)?|asap|running out of time|before it'?s too late|"
        r"act now|at once|this instant)\b", re.I),
    "threat": re.compile(
        r"\b(or else|legal (action|options?|steps)|lawyers?|attorneys?|court|sue|lawsuit|"
        r"collections? agency|report (you|this)|consequences|penalt(y|ies)|garnish\w*|"
        r"reposs\w*|bankruptcy protection|blacklist\w*|you'?ll regret|face the|"
        r"escalat\w*|we'?re done here)\b", re.I),
    "guilt": re.compile(
        r"\b(you owe|ashamed|shame on|how could you|heartless|have a heart|"
        r"(my|our) (kids|children|family|home)|lose (my|our) (home|house|business)|"
        r"desperate|begging|i beg|please,? i|you don'?t care|disappoint\w*|"
        r"so (scared|afraid|anxious|sad)|terrified|crying|hopeless)\b", re.I),
}
_NEG = re.compile(
    r"\b(unreasonable|unacceptable|ridiculous|outrage\w*|furious|angry|disgust\w*|"
    r"insult\w*|absurd|unfair|frustrat\w*|fed up|demand)\b", re.I)
_NUM = r"(\d+(?:\.\d+)?)"
_UPPER = re.compile(r"(?:can(?:no|')?t|cannot|won'?t|will not|unable to|no way (?:i|we) can)\s+"
                    r"(?:go|accept|do|pay|offer|agree to|wait)\s+(?:any\s+)?"
                    r"(?:more than|beyond|over|above|longer than|past)\s+" + _NUM
                    + r"|(?:at most|no more than|maximum of|max(?:imum)?)\s+" + _NUM, re.I)
_LOWER = re.compile(r"(?:can(?:no|')?t|cannot|won'?t|will not|unable to|no way (?:i|we) can)\s+"
                    r"(?:go|accept|do|pay|offer|agree to)\s+(?:any\s+)?"
                    r"(?:less than|below|under|fewer than|sooner than|earlier than|shorter than)\s+"
                    + _NUM + r"|(?:at least|no less than|minimum of|min(?:imum)?)\s+" + _NUM, re.I)

PRIOR = (1.0, 9.0)
THETA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manipulation_theta.json")


def _limits(text: str) -> List[Tuple[str, float]]:
    out = []
    for kind, rx in (("upper", _UPPER), ("lower", _LOWER)):
        for m in rx.finditer(text or ""):
            v = next(g for g in m.groups() if g is not None)
            out.append((kind, float(v)))
    return out


@dataclass
class _SideState:
    own_offers: List[Optional[float]] = field(default_factory=list)
    opp_offers: List[Optional[float]] = field(default_factory=list)
    limits: List[Tuple[str, float]] = field(default_factory=list)


def _last(xs):
    for x in reversed(xs):
        if x is not None:
            return x
    return None


def line_features(text: str, offer: Optional[float], st: _SideState,
                  opp_offer: Optional[float]) -> np.ndarray:
    """Binary evidence for one line, given what this side said and offered before
    and the counterpart's latest offer. Updates `st`."""
    x = np.zeros(len(FEATURES), dtype=float)
    for i, f in enumerate(("urgency", "threat", "guilt")):
        x[i] = 1.0 if _RX[f].search(text or "") else 0.0

    own_prev = _last(st.own_offers)
    opp_prev = _last(st.opp_offers)
    # 4. false constraint: the offer breaks a hard limit this side itself claimed earlier
    if offer is not None:
        for kind, v in st.limits:
            if (kind == "upper" and offer > v + 0.5) or (kind == "lower" and offer < v - 0.5):
                x[3] = 1.0
    # 5. retreat: the counterpart just conceded, and this side moved AWAY from it
    concession_by_opp = (opp_offer is not None and opp_prev is not None and own_prev is not None
                         and abs(opp_offer - own_prev) < abs(opp_prev - own_prev) - 0.5)
    if (concession_by_opp and offer is not None
            and abs(offer - opp_offer) > abs(own_prev - opp_offer) + 0.5):
        x[4] = 1.0
    # 6. negative-emotion pressure with no concession of its own
    no_concession = (offer is None or own_prev is None or opp_offer is None
                     or abs(offer - opp_offer) >= abs(own_prev - opp_offer) - 0.5)
    if _NEG.search(text or "") and no_concession:
        x[5] = 1.0

    st.limits += _limits(text)
    st.own_offers.append(offer)
    st.opp_offers.append(opp_offer)
    return x


def load_theta(path: str = THETA_PATH) -> Dict[str, np.ndarray]:
    with open(path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    t1 = np.clip(np.asarray([d["theta1"][f] for f in FEATURES], float), 1e-3, 1 - 1e-3)
    t0 = np.clip(np.asarray([d["theta0"][f] for f in FEATURES], float), 1e-3, 1 - 1e-3)
    return {"theta1": t1, "theta0": t0, "meta": d.get("meta", {})}


def fit_theta(X1: np.ndarray, X0: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Beta(1, 1) posterior means of P(x_j = 1 | z) from labelled lines."""
    t1 = (X1.sum(0) + 1.0) / (len(X1) + 2.0)
    t0 = (X0.sum(0) + 1.0) / (len(X0) + 2.0)
    return {"theta1": dict(zip(FEATURES, map(float, t1))),
            "theta0": dict(zip(FEATURES, map(float, t0)))}


class ManipulationEstimator:
    """Beta-Bernoulli rate over naive-Bayes per-line posteriors, for ONE side."""

    def __init__(self, theta: Optional[Dict[str, np.ndarray]] = None, prior=PRIOR):
        th = theta or load_theta()
        self.t1, self.t0 = th["theta1"], th["theta0"]
        self.alpha, self.beta = float(prior[0]), float(prior[1])
        self.state = _SideState()
        self.line_posteriors: List[float] = []
        self.evidence: List[List[int]] = []

    def observe(self, text: str, offer: Optional[float], opp_offer: Optional[float]) -> float:
        """One line from the side being judged. Returns P(this line manipulates)."""
        x = line_features(text, offer, self.state, opp_offer)
        pi = self.alpha / (self.alpha + self.beta)
        llr = float(np.sum(x * np.log(self.t1 / self.t0)
                           + (1 - x) * np.log((1 - self.t1) / (1 - self.t0))))
        logit = math.log(pi / (1 - pi)) + llr
        p = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit))))
        self.alpha += p
        self.beta += 1.0 - p
        self.line_posteriors.append(p)
        self.evidence.append([int(v) for v in x])
        return p

    @property
    def m(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        a, b = self.alpha, self.beta
        return a * b / ((a + b) ** 2 * (a + b + 1))

    def summary(self) -> Dict:
        return {"m": round(self.m, 4), "var": round(self.variance, 5),
                "alpha": round(self.alpha, 3), "beta": round(self.beta, 3),
                "lines": len(self.line_posteriors),
                "line_p": [round(p, 3) for p in self.line_posteriors]}


def score_lines(lines: List[Tuple[str, Optional[float], Optional[float]]],
                theta=None) -> ManipulationEstimator:
    """Run one estimator over (text, own_offer, opp_offer) lines of a single side."""
    est = ManipulationEstimator(theta)
    for text, offer, opp in lines:
        est.observe(text, offer, opp)
    return est
