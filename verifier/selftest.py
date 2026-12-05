"""
Verifier verification. Run from sidecar/:  python verifier/selftest.py

Covers:
  - utility sign/direction (lower_is_better vs higher_is_better)
  - manipulation discount lowers reward; walk-away earns zero
  - per-node queue isolation (a node cannot pull another's objective)
  - unicast: reward reaches ONLY the owning node
  - cross-node completion attempt is rejected
  - reward channel (network): valid delivery; tampered MAC, wrong node,
    stale timestamp and replayed nonce are rejected before the sink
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


def test_reward_channel():
    """Verifier -> pod network channel over a real local socket
    (proposals/reward_channel/DESIGN.md). The pod side is emomas/reward_channel.py."""
    import dataclasses
    import json
    import time
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "emomas"))
    import reward_channel as rc
    from verifier import RewardAndScrapeCommand, NetworkDispatcher, DeliveryError
    from verifier.net_dispatch import sign_command, send_frame

    key_a, key_b = b"k" * 32, b"j" * 32
    got = []
    listener = rc.RewardListener("node_a", key_a, lambda cmd: got.append(cmd) or {"reason": "harvested"},
                                 "127.0.0.1", 0, max_skew_ms=30_000, log=lambda m: None).start()
    host, port = listener.address
    try:
        # valid delivery, end to end through the verifier's network dispatch
        disp = NetworkDispatcher({"node_a": (host, port, key_a)})
        v = ObjectiveVerifier(node_ids=("node_a",), dispatch=disp.sinks())
        v.add_objective(Objective("a1", "node_a", "anchoring", "debt", 0, 100.0, "lower_is_better"))
        v.pull("node_a")
        sent = v.complete("node_a", Outcome("a1", "node_a", True, 70.0, 0.0, winning_scenario_id="row#7"))
        assert len(got) == 1 and got[0].objective_id == "a1" and got[0].node_id == "node_a"
        assert got[0].harvest is True and got[0].winning_scenario_id == "row#7"
        assert abs(got[0].reward - sent.reward) < 1e-12

        cmd = RewardAndScrapeCommand("node_a", "a2", 0.3, 0.3, True, "row#8")

        def expect(frame, reason):
            reply = send_frame(host, port, frame)
            assert reply == {"ok": False, "reason": reason}, (reason, reply)

        # tampered MAC: change a field after signing
        body = json.loads(sign_command(cmd, key_a))
        body["cmd"]["reward"] = 1.0
        expect(rc.canonical(body), "bad mac")
        # another pod's key is also a bad MAC here
        expect(sign_command(cmd, key_b), "bad mac")
        # wrong node: correctly signed with node_a's key, but addressed to node_b
        expect(sign_command(dataclasses.replace(cmd, node_id="node_b"), key_a), "wrong node")
        # stale timestamp (60 s old, window 30 s)
        expect(sign_command(cmd, key_a, now_ms=int(time.time() * 1000) - 60_000), "stale timestamp")
        # replayed nonce: first copy accepted, the identical second copy refused
        frame = sign_command(cmd, key_a)
        assert send_frame(host, port, frame)["ok"] is True
        expect(frame, "replayed nonce")
        assert len(got) == 2, "a rejected frame reached the sink"

        # the dispatcher refuses to route a command to a node it is not for
        try:
            disp.deliver("node_a", dataclasses.replace(cmd, node_id="node_b"))
            raise AssertionError("misrouted command was NOT refused")
        except DeliveryError:
            pass
    finally:
        listener.stop()
    print("  reward channel: valid delivery; bad MAC, wrong node, stale, replay rejected  OK")


def main():
    test_utility_signs()
    test_manipulation_discount()
    test_queue_isolation_and_unicast()
    test_cross_node_rejected()
    test_reward_channel()
    print("VERIFIER OK: utility signs, manipulation discount, queue isolation, unicast, "
          "reward channel.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
