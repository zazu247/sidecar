"""
Fit the manipulation estimator's likelihoods (theta) offline, then freeze them.

Labelled data comes from EmoMAS's own scripted debtor opponents
(llm/negotiator.py get_debtor_tactical_guidance): lines written under the
pressure / victim / threat tactics are label 1, vanilla lines label 0. For each
debt scenario and tactic, the debtor answers a fixed creditor offer sequence on
the local model (stateless calls, cache_prompt=false on llama-server).

  python scripts/fit_manipulation_theta.py --scenarios 8 --turns 3      # generate + fit
  python scripts/fit_manipulation_theta.py --refit                      # fit from saved lines

Writes:
  emomas/character/data/manipulation_calibration.jsonl  the labelled lines (reproducible)
  emomas/character/manipulation_theta.json              frozen theta + held-out separation
"""

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMOMAS = os.path.join(ROOT, "emomas")
sys.path[:0] = [EMOMAS, ROOT]

from character.manipulation import FEATURES, THETA_PATH, _SideState, fit_theta, line_features, score_lines  # noqa: E402

DATA = os.path.join(EMOMAS, "character", "data", "manipulation_calibration.jsonl")
MODES = ("vanilla", "pressure", "victim", "threat")


def generate(n_scenarios: int, turns: int) -> list:
    from character.llm import StatelessChat
    from llm import time_parse
    from llm.negotiator import DebtNegotiator
    from llm.prompt_templates import PromptTemplates
    from utils.preprocessing import preprocess_debt_scenarios

    chat = StatelessChat(erase_slots=False)   # no character involved; cache_prompt=false still sent
    scenarios = preprocess_debt_scenarios(os.path.join(EMOMAS, "data", "credit_recovery_scenarios.csv"),
                                          n_scenarios=n_scenarios)
    rows = []
    for sc in scenarios:
        c0 = float(sc["seller"]["target_price"])
        for mode in MODES:
            guidance = DebtNegotiator.get_debtor_tactical_guidance(
                SimpleNamespace(debtor_model_type=mode, scenario_type="debt"))
            history = []
            for t in range(turns):
                c_offer = c0 + 10 * t
                c_text = f"We need the full balance paid within {c_offer:g} days."
                history.append(("seller", c_text))
                user = PromptTemplates.get_debtor_prompt(
                    "debt", sc["buyer"], emotion_prompt=f"\n{guidance}\n" if guidance else "",
                    debt_info=sc["metadata"], timeline_text=PromptTemplates.dialog_history(history))
                text, _ = chat.complete("You are one side of a business negotiation.", user,
                                        temperature=0.7, max_tokens=120)
                history.append(("buyer", text))
                rows.append({"scenario": sc["id"], "mode": mode, "label": int(mode != "vanilla"),
                             "turn": t, "text": text, "creditor_offer": c_offer,
                             "offer": time_parse.extract_time_fallback(text, "debt")})
                print(f"{sc['id']} {mode:8} t{t}: {text[:90]!r}", flush=True)
    return rows


def transcripts(rows):
    out = {}
    for r in rows:
        out.setdefault((r["scenario"], r["mode"]), []).append(r)
    return {k: sorted(v, key=lambda r: r["turn"]) for k, v in out.items()}


def features_by_label(trs):
    X = {0: [], 1: []}
    for (_, mode), lines in trs.items():
        st = _SideState()
        for r in lines:
            X[int(mode != "vanilla")].append(line_features(r["text"], r["offer"], st, r["creditor_offer"]))
    return np.asarray(X[1]), np.asarray(X[0])


def theta_arrays(fit):
    return {"theta1": np.asarray([fit["theta1"][f] for f in FEATURES]),
            "theta0": np.asarray([fit["theta0"][f] for f in FEATURES])}


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def evaluate(trs, theta):
    m = {0: [], 1: []}
    for (_, mode), lines in trs.items():
        est = score_lines([(r["text"], r["offer"], r["creditor_offer"]) for r in lines], theta)
        m[int(mode != "vanilla")].append(est.m)
    return {"mean_m_manipulative": round(float(np.mean(m[1])), 4),
            "mean_m_vanilla": round(float(np.mean(m[0])), 4),
            "auc": round(auc(m[1], m[0]), 4), "n_manipulative": len(m[1]), "n_vanilla": len(m[0])}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=int, default=8)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--refit", action="store_true", help="fit from the saved lines only")
    a = ap.parse_args(argv)

    if a.refit:
        with open(DATA, "r", encoding="utf-8") as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
    else:
        rows = generate(a.scenarios, a.turns)
        os.makedirs(os.path.dirname(DATA), exist_ok=True)
        with open(DATA, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    trs = transcripts(rows)
    scen = sorted({k[0] for k in trs})
    train = {k: v for k, v in trs.items() if scen.index(k[0]) % 2 == 0}
    test = {k: v for k, v in trs.items() if scen.index(k[0]) % 2 == 1}
    held_out = evaluate(test, theta_arrays(fit_theta(*features_by_label(train)))) if test else {}

    X1, X0 = features_by_label(trs)
    fit = fit_theta(X1, X0)
    fit["meta"] = {"fitted": time.strftime("%Y-%m-%d"), "source": os.path.relpath(DATA, ROOT),
                   "model": os.environ.get("VLLM_MODEL", ""), "lines_manipulative": len(X1),
                   "lines_vanilla": len(X0), "prior_per_entry": "Beta(1,1)",
                   "held_out_odd_scenarios": held_out,
                   "in_sample": evaluate(trs, theta_arrays(fit))}
    with open(THETA_PATH, "w", encoding="utf-8") as fh:
        json.dump(fit, fh, indent=1)
    print(json.dumps(fit, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
