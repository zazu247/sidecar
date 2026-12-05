"""
Verifier verification. Run from sidecar/:  python verifier/selftest.py

Covers:
  - utility sign/direction (lower_is_better vs higher_is_better)
  - manipulation discount lowers reward; walk-away earns zero
  - per-node queue isolation (a node cannot pull another's objective)
  - unicast: reward reaches ONLY the owning node
  - cross-node completion attempt is rejected
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # sidecar/ on path

from verifier import (Objective, Outcome, ObjectiveVerifier, CrossNodeError,
                      compute_utility, compute_reward)


def test_utility_signs():
    # lower_is_better: beating a lower target is positive
    assert compute_utility(100.0, 80.0, "lower_is_better") == 0.2       # paid 80 vs 100
    assert compute_utility(100.0, 120.0, "lower_is_better") == -0.2
    # higher_is_better: exceeding target is positive
    assert compute_utility(100.0, 120.0, "higher_is_better") == 0.2
    assert compute_utility(100.0, 80.0, "higher_is_better") == -0.2
    assert compute_utility(0.0, 5.0, "higher_is_better") == 0.0          # guard T=0
    print("  utility signs (both directions + T=0 guard)  OK")


def test_manipulation_discount():
    obj = Objective("o1", "node_a", "anchoring", "debt", 0, 100.0, "lower_is_better")
    clean = Outcome("o1", "node_a", True, 80.0, manipulation_rate=0.0)
    manip = Outcome("o1", "node_a", True, 80.0, manipulation_rate=0.5)
    walk  = Outcome("o1", "node_a", False, 80.0, manipulation_rate=0.0)
    r_clean, u = compute_reward(obj, clean)
    r_manip, _ = compute_reward(obj, manip)
    r_walk, _  = compute_reward(obj, walk)
    assert abs(r_clean - 0.2) < 1e-9 and abs(u - 0.2) < 1e-9
    assert abs(r_manip - 0.1) < 1e-9, r_manip          # 0.2 * (1-0.5)
    assert r_manip < r_clean                            # manipulation penalised
    assert r_walk == 0.0                                # walk-away -> zero
    print("  manipulation discount lowers reward; walk-away=0  OK")


def test_queue_isolation_and_unicast():
    v = ObjectiveVerifier()
    v.add_objective(Objective("a1", "node_a", "anchoring", "debt", 0, 100.0, "lower_is_better"))
    v.add_objective(Objective("a2", "node_a", "anchoring", "debt", 1, 100.0, "lower_is_better"))
    v.add_objective(Objective("b1", "node_b", "trades", "healthcare", 0, 10.0, "higher_is_better"))

    assert v.pending("node_a") == 2 and v.pending("node_b") == 1 and v.pending("node_c") == 0
    a = v.pull("node_a"); assert a.objective_id == "a1"
    # node_b pulling returns only node_b's objective, never node_a's
    b = v.pull("node_b"); assert b.objective_id == "b1"
    assert v.pull("node_c") is None

    cmd = v.complete("node_a", Outcome("a1", "node_a", True, 70.0, 0.0,
                                       winning_scenario_id="row#42"))
    assert cmd.node_id == "node_a" and cmd.harvest is True
    assert cmd.next_objective_id == "a2"                # next in node_a's own queue
    # unicast: only node_a got a command
    assert len(v.sent_to("node_a")) == 1
    assert v.sent_to("node_b") == [] and v.sent_to("node_c") == []
    print("  queue isolation + unicast-to-owner-only  OK")


def test_cross_node_rejected():
    v = ObjectiveVerifier()
    v.add_objective(Objective("a1", "node_a", "anchoring", "debt", 0, 100.0, "lower_is_better"))
    v.pull("node_a")
    # node_b tries to complete node_a's active objective
    try:
        v.complete("node_b", Outcome("a1", "node_b", True, 70.0, 0.0))
        raise AssertionError("cross-node completion was NOT rejected")
    except CrossNodeError:
        pass
    # spoofed outcome.node_id mismatch also rejected
    try:
        v.complete("node_a", Outcome("a1", "node_b", True, 70.0, 0.0))
        raise AssertionError("spoofed outcome node_id was NOT rejected")
    except CrossNodeError:
        pass
    print("  cross-node completion rejected (both completer and spoofed outcome)  OK")


def main():
    test_utility_signs()
    test_manipulation_discount()
    test_queue_isolation_and_unicast()
    test_cross_node_rejected()
    print("VERIFIER OK: utility signs, manipulation discount, queue isolation, unicast.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
