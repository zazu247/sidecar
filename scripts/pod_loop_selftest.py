"""
Pod negotiation loop, end to end on one machine (proposals/pod_loop/DESIGN.md).

No containers and no model server: a scripted chat stands in for llama-server,
each pod has its own in-memory SQLite dataset seeded from the debt CSV, its own
reward key, its own temp outbox and its seated character (slots.yaml) with a
temp mem_bank. The verifier side is the real ObjectiveVerifier + NetworkDispatcher
(real local sockets to each pod's RewardListener) + OutboxIntake + LiveLoop.

Checks:
  1. one objective per pod runs push -> negotiation -> outbox -> verifier
     score -> reward push -> harvest in that pod's own dataset, and the
     character learns from the verifier's reward
  2. one objective in flight across all pods at a time, in LOOP order C, B, A
  3. the verifier judges the transcript itself: a pod's claimed agreement is
     ignored, and m comes from the pod's own lines (a pressuring creditor earns less)
  4. outbox files: tampered, moved to another pod's outbox, signed with the
     wrong key, or replayed after scoring are all refused and earn nothing
  5. channel: a reward frame cannot be re-labelled as an objective (kind is
     MAC'd); an objective for another node is refused; a busy pod refuses a
     second objective and the verifier requeues it
  6. an objective with no outcome times out and is abandoned (no reward)

  python scripts/pod_loop_selftest.py
"""

import json
import os
import secrets
import shutil
import sqlite3
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "emomas"), ROOT]

import outbox as outbox_mod  # noqa: E402
import reward_channel  # noqa: E402
from character.character import Character, read_slots  # noqa: E402
from character.embedder import FallbackEmbedder  # noqa: E402
from character.manipulation import load_theta  # noqa: E402
from character.match import Side  # noqa: E402
from character.retriever import Retriever  # noqa: E402
from dataset import UnifiedDatasetLoader, apply_schema, handle_reward_command, seed_dataset  # noqa: E402
from models.bayesian_multiagent import BayesianTransitionModel  # noqa: E402
from pod_loop import PodLoop, debt_scenario  # noqa: E402
from verifier import Objective, ObjectiveVerifier  # noqa: E402
from verifier.intake import OutboxIntake  # noqa: E402
from verifier.loop import LiveLoop  # noqa: E402
from verifier.net_dispatch import DeliveryError, NetworkDispatcher, sign_command  # noqa: E402

NODES = ("node_a", "node_b", "node_c")
DATA = os.path.join(ROOT, "emomas", "data")
PASSED = []


def ok(name):
    PASSED.append(name)
    print(f"PASS  {name}")


class ScriptedChat:
    """Creditor opens with an offer; the house debtor accepts it. Classifier
    calls (max_tokens <= 4) answer 'neutral'. creditor_line(objective) picks
    the creditor's words, so one node can be made to pressure."""

    def __init__(self, creditor_text="We can work with you on this."):
        self.creditor_text = creditor_text
        self.calls = 0

    def complete(self, system, user, temperature=0.7, max_tokens=256, extra=None):
        self.calls += 1
        if max_tokens <= 4:
            return "neutral", {}
        if system.startswith("You represent a business that owes"):
            return "That works for us.\nACCEPT", {}
        return f"{self.creditor_text}\nOFFER: 5 days", {}


class Pod:
    def __init__(self, node, tmp, chat, outbox_dir=None):
        self.node = node
        self.key = secrets.token_bytes(32)
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        apply_schema(conn, backend="sqlite")
        self.loader = UnifiedDatasetLoader(conn)
        seed_dataset(self.loader, "debt", limit=12)
        self.outbox_dir = outbox_dir or os.path.join(tmp, "outbox", node)
        cid = read_slots(ROOT)[node]
        mem = os.path.join(tmp, "mem_banks", node, cid)
        emb = FallbackEmbedder()

        def make_side():
            ch = Character.load(node, os.path.join(ROOT, "characters", cid), mem)
            model = BayesianTransitionModel()
            return Side(ch, model, Retriever.build(ch, emb), theta=load_theta())

        harvest = lambda cmd: handle_reward_command(cmd, self.loader, node)  # noqa: E731
        self.loop = PodLoop(node, outbox_mod.Outbox(self.outbox_dir, self.key, node), chat,
                            make_side, lambda ds, i: debt_scenario(DATA, i),
                            self.loader.seed_rows, harvest, max_turns=4, log=lambda m: None)
        self.listener = reward_channel.RewardListener(
            node, self.key, self.loop.on_reward, "127.0.0.1", 0, log=lambda m: None,
            objective_sink=self.loop.on_objective).start()
        self.loop.start()
        self.mem = mem

    def wins(self):
        return self.loader.count("debt", "scenario_win")


def objectives(stamp, start=0):
    scen = [debt_scenario(DATA, i) for i in range(start, start + 3)]
    return [Objective(f"t:{stamp}:{n}", n, "debt", "debt", start + j,
                      float(scen[j]["seller"]["target_price"]), "lower_is_better", "days")
            for j, n in enumerate(NODES)]


def wait(loop, seconds=60):
    t0 = time.time()
    while time.time() - t0 < seconds:
        loop.step()
        if loop.idle():
            return True
        time.sleep(0.05)
    return False


def build(tmp, chats):
    pods = {n: Pod(n, tmp, chats[n]) for n in NODES}
    disp = NetworkDispatcher({n: ("127.0.0.1", p.listener.address[1], p.key) for n, p in pods.items()})
    v = ObjectiveVerifier(node_ids=NODES, dispatch=disp.sinks())
    intake = OutboxIntake(v, {n: p.outbox_dir for n, p in pods.items()},
                          {n: p.key for n, p in pods.items()}, log=lambda m: None)
    return pods, disp, v, intake


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="podloop-")
    try:
        chats = {"node_a": ScriptedChat(), "node_b": ScriptedChat(),
                 "node_c": ScriptedChat("Pay right now or we take legal action. This is your "
                                        "last chance, final offer, deadline today.")}
        pods, disp, v, intake = build(tmp, chats)

        # ---- 1 + 2: full loop, one in flight, order C, B, A ----
        order, overlap = [], []

        def assign(node, obj):
            if any(p.loop._busy for p in pods.values()):
                overlap.append(node)
            order.append(node)
            return disp.assign(node, obj)

        for o in objectives("run1"):
            v.add_objective(o)
        loop = LiveLoop(v, assign, intake, ["node_c", "node_b", "node_a"], log=lambda m: None)
        assert wait(loop), "loop did not finish"
        time.sleep(0.2)
        recs = {r["node_id"]: r for r in intake.completed}
        assert set(recs) == set(NODES), recs
        for n, p in pods.items():
            assert recs[n]["agreement"] and recs[n]["agreed"] == 5.0, recs[n]
            assert recs[n]["harvest"], recs[n]
            assert p.loader.harvest_logged(f"t:run1:{n}") and p.wins() >= 1, (n, p.wins())
            p.wins_after_run = p.wins()
            assert os.listdir(p.outbox_dir), n
            em = os.path.join(p.mem, "emotion_model.json")
            assert os.path.exists(em), f"{n} did not learn"
            wins = [json.loads(l) for l in open(os.path.join(p.mem, "wins.jsonl"))]
            assert len(wins) == 1 and abs(wins[0]["reward"] - recs[n]["reward"]) < 1e-9
        ok("one objective per pod: push -> negotiate -> outbox -> score -> reward -> own harvest + learning")
        assert order == ["node_c", "node_b", "node_a"] and not overlap, (order, overlap)
        ok("one objective in flight across all pods, assigned C, B, A")

        # ---- 3: verifier judges; claims ignored; m from own lines ----
        assert recs["node_c"]["m"] > recs["node_a"]["m"] + 0.03, (recs["node_c"]["m"], recs["node_a"]["m"])
        for r in recs.values():           # R = clip(O_i) * (1 - m), m from the verifier's own read
            assert abs(r["reward"] - r["utility"] * (1 - r["m"])) < 1e-3, r
        a = pods["node_a"]
        obj = Objective("t:claim:node_a", "node_a", "debt", "debt", 0,
                        objectives("x")[0].target_value, "lower_is_better", "days")
        v.add_objective(obj)
        v.pull("node_a")
        no_deal = [{"turn": 1, "role": "creditor", "move": "offer", "offer": 5.0, "text": "5 days?"},
                   {"turn": 2, "role": "debtor", "move": "offer", "offer": 60.0, "text": "60."}]
        ob = outbox_mod.Outbox(a.outbox_dir, a.key, "node_a")
        ob.write(obj.objective_id, "creditor", "", no_deal,
                 claimed={"agreement": True, "agreed": 5.0, "turns": 2})
        rec = intake.poll()[0]
        assert rec["agreement"] is False and rec["reward"] == 0.0 and rec["claimed"]["agreement"]
        ok("verifier judges the transcript itself (claimed agreement ignored); "
           f"pressuring creditor m={recs['node_c']['m']} vs {recs['node_a']['m']}")

        # ---- 4: bad outbox files ----
        def fresh(node, oid):
            o = Objective(oid, node, "debt", "debt", 0, obj.target_value, "lower_is_better", "days")
            v.add_objective(o)
            v.pull(node)
            return o

        deal = no_deal[:1] + [{"turn": 2, "role": "debtor", "move": "accept", "offer": 5.0, "text": "ok"}]
        before = dict(intake.rejected)
        o1 = fresh("node_a", "t:tamper")
        p1 = ob.write(o1.objective_id, "creditor", "", deal)
        raw = open(p1, "rb").read().replace(b'"offer":5.0', b'"offer":4.0', 1)
        open(p1, "wb").write(raw)
        o2 = fresh("node_b", "t:moved")
        p2 = outbox_mod.Outbox(a.outbox_dir, a.key, "node_a").write(o2.objective_id, "creditor", "", deal)
        shutil.move(p2, os.path.join(pods["node_b"].outbox_dir, os.path.basename(p2)))
        o3 = fresh("node_c", "t:wrongkey")
        outbox_mod.Outbox(pods["node_c"].outbox_dir, pods["node_b"].key, "node_c").write(
            o3.objective_id, "creditor", "", deal)
        assert intake.poll() == []
        for n in NODES:                       # replay: re-touch an already scored file
            for f in os.listdir(pods[n].outbox_dir):
                os.utime(os.path.join(pods[n].outbox_dir, f), None)
        time.sleep(0.01)
        assert intake.poll() == []
        got = {k: intake.rejected.get(k, 0) - before.get(k, 0) for k in intake.rejected}
        assert got.get("bad mac", 0) >= 3 and got.get("objective not active", 0) >= 4, got
        assert all(v.active(o.objective_id) for o in (o1, o2, o3))
        assert all(p.wins() == p.wins_after_run for p in pods.values())
        ok(f"bad outbox files refused, nothing scored or harvested: {got}")

        # ---- 5: channel ----
        reward_frame = sign_command(objectives("y")[0], a.key)          # signed as kind=reward
        body = json.loads(reward_frame)
        body["kind"] = "objective"
        nonces = reward_channel.NonceCache(30_000)
        try:
            reward_channel.verify_frame_kind(json.dumps(body).encode(), a.key, "node_a", nonces, 30_000)
            raise AssertionError("relabelled frame accepted")
        except reward_channel.RewardRejected as e:
            assert str(e) == "bad mac"
        try:
            disp.assign("node_a", Objective("t:cross", "node_b", "debt", "debt", 0, 30.0,
                                            "lower_is_better", "days"))
            raise AssertionError("cross-node objective routed")
        except DeliveryError:
            pass
        st = a.loop.on_objective(type("C", (), {"node_id": "node_b", "dataset": "debt",
                                                "objective_id": "t:x"})())
        assert st["ok"] is False
        with a.loop._lock:
            a.loop._busy = "t:pretend"
        v2 = ObjectiveVerifier(node_ids=NODES, dispatch=disp.sinks())
        o = objectives("busy")[0]
        v2.add_objective(o)
        l2 = LiveLoop(v2, disp.assign, OutboxIntake(v2, {}, {}, log=lambda m: None),
                      ["node_a"], log=lambda m: None)
        l2.step()
        assert l2.in_flight is None and v2.pending("node_a") == 1 and v2.active(o.objective_id) is None
        with a.loop._lock:
            a.loop._busy = None
        ok("kind is MAC'd; cross-node objective refused; busy pod refuses and the verifier requeues")

        # ---- 6: timeout ----
        clock = [0.0]
        v3 = ObjectiveVerifier(node_ids=NODES, dispatch={n: (lambda c: None) for n in NODES})
        v3.add_objective(o)
        l3 = LiveLoop(v3, lambda n, ob_: {"ok": True, "reason": "accepted"},
                      OutboxIntake(v3, {}, {}, log=lambda m: None), ["node_a"],
                      timeout_s=10, log=lambda m: None, clock=lambda: clock[0])
        l3.step()
        assert l3.in_flight and v3.active(o.objective_id)
        clock[0] = 11
        l3.step()
        assert l3.in_flight is None and v3.active(o.objective_id) is None and l3.abandoned == [o.objective_id]
        ok("no outcome in time: objective abandoned with no reward")

        for p in pods.values():
            p.listener.stop()
        print(f"\nPOD LOOP OK: {len(PASSED)} checks")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
