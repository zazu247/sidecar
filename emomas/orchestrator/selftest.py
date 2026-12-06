"""
Orchestrator verification. Run:  python emomas/orchestrator/selftest.py

No model servers: a scripted chat stands in for the model and records every
call, and the RAG uses the hashing embedder. Checks:
  1. the effect posterior: prior with no data, moves toward the evidence, narrows
  2. the planner: a good reply gives 3 parts; bad replies are retried, then refused;
     unknown categories and odd fit values are cleaned
  3. assignment: one part per character, best total of fit + weighted sampled effect
  4. the judge: blind (no character text), both orders, position bias cancels
  5. end to end: each character answers only its own part; with and without the
     emowrap use the same user message and differ only in the system message;
     effects land in each character's own ledger (owner-stamped); a measured
     effect changes the next assignment; operator messages reach the with-emowrap
     call of that character only; a judge failure records no effect
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

_EMOMAS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ROOT = os.path.dirname(_EMOMAS)
sys.path[:0] = [_EMOMAS, _ROOT]

from character import inbox  # noqa: E402
from character.character import SLOTS, Character, OwnershipError, read_slots  # noqa: E402
from character.embedder import FallbackEmbedder  # noqa: E402
from character.feed import Feed  # noqa: E402
from character.retriever import Retriever  # noqa: E402

from orchestrator import Agent, EffectLedger, Orchestrator, OrchestratorError, posterior  # noqa: E402
from orchestrator.effects import PRIOR_MEAN, PRIOR_VAR  # noqa: E402
from orchestrator.judge import JUDGE_SYSTEM, JudgeError, judge_pair  # noqa: E402
from orchestrator.orchestrator import MERGE_SYSTEM, NEUTRAL_SYSTEM  # noqa: E402
from orchestrator.planner import Part, PlanError, assign, parse_parts, split_task  # noqa: E402

PASSED = []
WRAP_MARK = "[wrapped]"


def ok(name: str) -> None:
    PASSED.append(name)
    print(f"PASS  {name}")


# ---------------------------------------------------------------- scripted model
def plan_json(ids, categories=("analysis", "communication", "critique"), fit=None):
    fit = fit or {}
    return json.dumps({"parts": [
        {"title": f"Part {i + 1}", "instructions": f"Do step {i + 1} of the task.",
         "category": c, "fit": fit.get(i, {cid: 0.5 for cid in ids})}
        for i, c in enumerate(categories)]})


class ScriptedChat:
    """Answers by the kind of call; records (system, user) for every call."""

    def __init__(self, ids, plan=None, wrap_score=8.0, plain_score=5.0, judge_bias=0.0,
                 judge_reply=None):
        self.ids = ids
        self.plan = plan or plan_json(ids)
        self.wrap_score, self.plain_score, self.judge_bias = wrap_score, plain_score, judge_bias
        self.judge_reply = judge_reply
        self.log = []
        self.calls = 0

    def complete(self, system, user, temperature=0.7, max_tokens=256, extra=None):
        self.log.append((system, user))
        self.calls += 1
        if system.startswith("You are a planner"):
            return self.plan, {}
        if system == JUDGE_SYSTEM:
            if self.judge_reply is not None:
                return self.judge_reply, {}
            a1 = user.split("Answer 1:\n", 1)[1].split("\n\nAnswer 2:", 1)[0]
            a2 = user.split("Answer 2:\n", 1)[1].split("\n\nScore each", 1)[0]

            def score(a):
                return self.wrap_score if WRAP_MARK in a else self.plain_score
            s1 = min(10.0, score(a1) + self.judge_bias)
            return json.dumps({"answer_1": s1, "answer_2": score(a2)}), {}
        if system == MERGE_SYSTEM:
            return "merged answer", {}
        if user.startswith("Between cycles"):
            return "Understood.", {}
        part = user.split("Your part: ", 1)[1].split("\n", 1)[0]
        if system == NEUTRAL_SYSTEM:
            return f"plain answer to {part}", {}
        return f"{WRAP_MARK} answer to {part}", {}


def _tmp_root():
    d = tempfile.mkdtemp(prefix="orchselftest_")
    shutil.copytree(os.path.join(_ROOT, "characters"), os.path.join(d, "characters"))
    shutil.copy(os.path.join(_ROOT, "slots.yaml"), os.path.join(d, "slots.yaml"))
    os.makedirs(os.path.join(d, "mem_banks"))
    return d


def _agents(root):
    emb = FallbackEmbedder()
    cast = read_slots(root)
    out = []
    for slot in SLOTS:
        ch = Character.for_slot(slot, root, cast[slot])
        out.append(Agent(ch, Retriever.build(ch, emb)))
    return out


# ---------------------------------------------------------------- 1
def test_posterior():
    p0 = posterior([])
    assert (p0.mean, p0.var, p0.n) == (PRIOR_MEAN, PRIOR_VAR, 0)
    p5 = posterior([0.3] * 5)
    p20 = posterior([0.3] * 20)
    assert 0 < p5.mean < p20.mean < 0.3 + 1e-9 and p20.var < p5.var < p0.var
    assert abs(p20.mean - 0.3) < 0.02
    assert posterior([-0.2] * 10).mean < 0
    ok("1 effect posterior: prior with no data, moves toward the evidence, narrows with more")


# ---------------------------------------------------------------- 2
def test_planner():
    ids = ["x", "y", "z"]
    parts = parse_parts("Sure! " + plan_json(ids) + " hope this helps", ids)
    assert len(parts) == 3 and [p.category for p in parts] == ["analysis", "communication", "critique"]
    odd = json.dumps({"parts": [
        {"title": "A", "instructions": "a", "category": "Dance", "fit": {"x": 7, "y": "?"}},
        {"title": "B", "instructions": "b", "category": "planning", "fit": {"x": -1}},
        {"title": "C", "instructions": "c", "category": "creative"}]})
    p = parse_parts(odd, ids)
    assert p[0].category == "analysis" and p[0].fit == {"x": 1.0, "y": 0.5, "z": 0.5}
    assert p[1].fit["x"] == 0.0 and p[2].fit == {"x": 0.5, "y": 0.5, "z": 0.5}
    empty_title = json.dumps({"parts": [{"title": "", "instructions": "x"}] * 3})
    for bad in ("no json here", '{"parts": []}', empty_title, plan_json(ids)[:-5]):
        try:
            parse_parts(bad, ids)
            raise AssertionError(f"bad plan accepted: {bad[:40]!r}")
        except PlanError:
            pass

    class Flaky:
        def __init__(self, replies):
            self.replies, self.n = list(replies), 0

        def complete(self, system, user, **kw):
            self.n += 1
            return self.replies.pop(0), {}

    class Ch:
        def __init__(self, cid):
            self.character_id = cid
            self.spec = {"id": cid, "display_name": cid, "disposition": "d", "risk_tolerance": "r",
                         "emotional_register": "e", "opening_style": "o", "body": "body"}

    chars = [Ch(i) for i in ids]
    flaky = Flaky(["garbage", plan_json(ids)])
    assert len(split_task(flaky, "task", chars)) == 3 and flaky.n == 2
    try:
        split_task(Flaky(["garbage", "still garbage"]), "task", chars)
        raise AssertionError("planner accepted two bad replies")
    except PlanError:
        pass
    try:
        split_task(Flaky([]), "  ", chars)
        raise AssertionError("empty task accepted")
    except PlanError:
        pass
    ok("2 planner: 3 parts from a JSON reply (prose around it ignored); bad category/fit cleaned; "
       "wrong count, empty fields, broken JSON refused; one retry, then a loud failure")


# ---------------------------------------------------------------- 3
def test_assign():
    ids = ["x", "y", "z"]
    parts = [Part("A", "a", "analysis", {"x": 0.9, "y": 0.1, "z": 0.1}),
             Part("B", "b", "communication", {"x": 0.8, "y": 0.9, "z": 0.1}),
             Part("C", "c", "critique", {"x": 0.1, "y": 0.1, "z": 0.2})]
    owners, detail = assign(parts, ids, lambda cid, cat: 0.0)
    assert owners == ["x", "y", "z"] and len(set(owners)) == 3, owners
    assert detail[0]["fit"] == 0.9 and detail[0]["score"] == 0.9
    # z has a large learned effect for analysis: evidence beats the planner's guess
    owners, _ = assign(parts, ids, lambda cid, cat: 1.0 if (cid, cat) == ("z", "analysis") else 0.0)
    assert owners[0] == "z", owners
    owners, _ = assign(parts, ids, lambda cid, cat: 1.0 if (cid, cat) == ("z", "analysis") else 0.0,
                       explore_weight=0.0)
    assert owners[0] == "x", "explore_weight 0 must ignore effects"
    try:
        assign(parts[:2], ids, lambda c, k: 0.0)
        raise AssertionError("2 parts for 3 characters accepted")
    except ValueError:
        pass
    ok("3 assignment: one part per character, max fit + weighted sampled effect; a learned "
       "effect overrides the planner's fit; weight 0 ignores effects")


# ---------------------------------------------------------------- 4
def test_judge():
    ids = ["x", "y", "z"]
    chat = ScriptedChat(ids, judge_bias=2.0)       # always adds 2 to whichever answer is first
    v = judge_pair(chat, "task", "Part 1", "do it", f"{WRAP_MARK} a", "plain b")
    assert (v.score_with, v.score_without) == (9.0, 6.0) and abs(v.effect - 0.3) < 1e-9, v
    same = judge_pair(ScriptedChat(ids, judge_bias=2.0), "t", "P", "i", "plain a", "plain b")
    assert same.effect == 0.0, "position bias was not cancelled"
    judge_calls = [(s, u) for s, u in chat.log if s == JUDGE_SYSTEM]
    assert len(judge_calls) == 2
    assert judge_calls[0][1].index(WRAP_MARK) < judge_calls[0][1].index("plain b")
    assert judge_calls[1][1].index("plain b") < judge_calls[1][1].index(WRAP_MARK)
    for _, u in judge_calls:
        assert "emowrap" not in u.lower() and "character" not in u.lower()
    try:
        judge_pair(ScriptedChat(ids, judge_reply="I think the first one"), "t", "P", "i", "a", "b")
        raise AssertionError("an unreadable verdict was accepted")
    except JudgeError:
        pass
    try:
        judge_pair(ScriptedChat(ids, judge_reply='{"answer_1": 14, "answer_2": 3}'), "t", "P", "i", "a", "b")
        raise AssertionError("an out-of-range score was accepted")
    except JudgeError:
        pass
    ok("4 judge: blind, scores both orders and averages (a +2 first-position bias cancels to "
       "effect 0); unreadable or out-of-range verdicts are refused")


# ---------------------------------------------------------------- 5
def test_end_to_end():
    root = _tmp_root()
    feed_file = os.path.join(root, "feed.jsonl")
    try:
        agents = _agents(root)
        ids = [a.character_id for a in agents]
        names = {a.character_id: a.character.spec["display_name"] for a in agents}
        target = agents[1]
        inbox.post(target.character.mem_bank, "Keep it short and cite one risk.")
        chat = ScriptedChat(ids)
        orch = Orchestrator(chat, agents, Feed("t1", feed_file), k=2, seed=0)
        res = orch.run("Write a plan for a fair repayment schedule.", "t1")

        owners = [p["character"] for p in res["parts"]]
        assert sorted(owners) == sorted(ids), owners
        assert res["final"] == "merged answer"
        assert res["operator_messages"] == {target.character_id: ["Keep it short and cite one risk."]}
        work = [(s, u) for s, u in chat.log if "Your part: " in u]
        assert len(work) == 6
        for p in res["parts"]:
            calls = [(s, u) for s, u in work if f"Your part: {p['title']}\n" in u]
            assert len(calls) == 2, p["title"]
            (s1, u1), (s2, u2) = calls
            assert u1 == u2, "with and without the emowrap must get the same user message"
            assert s2 == NEUTRAL_SYSTEM and names[p["character"]] in s1
            others = [q["instructions"] for q in res["parts"] if q is not p]
            assert not any(o in u1 for o in others), "a character saw another character's part"
            has_msg = "Keep it short and cite one risk." in s1
            assert has_msg == (p["character"] == target.character_id), "operator message misrouted"
            assert p["effect"] == 0.3 and p["score_with"] == 8.0 and p["score_without"] == 5.0
        for a in agents:
            rows = EffectLedger(a.character).records()
            assert len(rows) == 1 and rows[0]["owner"] == a.character.owner() and rows[0]["effect"] == 0.3
        with open(feed_file, encoding="utf-8") as fh:
            kinds = [json.loads(line)["kind"] for line in fh]
        for k in ("message", "reply", "orch_split", "orch_part", "orch_judge", "orch_learn"):
            assert k in kinds, k
        assert inbox.unread(target.character.mem_bank) == []

        # learning steers assignment. Thompson sampling is random, so count over
        # seeds how often agents[2] gets the "analysis" part before and after it has
        # a strong measured effect there (the judge gives no verdict in these runs,
        # so they add nothing to the ledgers).
        neutral_fit = {i: {cid: 0.5 for cid in ids} for i in range(3)}

        def analysis_wins(tag):
            n = 0
            for seed in range(30):
                r = Orchestrator(ScriptedChat(ids, plan=plan_json(ids, fit=neutral_fit),
                                              judge_reply="n/a"),
                                 agents, k=0, seed=seed).run("Another task.", f"{tag}_{seed}")
                n += r["parts"][0]["character"] == agents[2].character_id
            return n

        before_wins = analysis_wins("before")
        led = EffectLedger(agents[2].character)
        for _ in range(15):
            led.add({"task_id": "seed", "category": "analysis", "effect": 0.6})
        after_wins = analysis_wins("after")
        assert after_wins >= 18 and after_wins >= before_wins + 8, (before_wins, after_wins)

        # a judge failure records the answers but no effect
        before = len(EffectLedger(agents[0].character).records())
        res3 = Orchestrator(ScriptedChat(ids, judge_reply="no idea"), agents, k=0, seed=2).run("T3", "t3")
        assert all(p["effect"] is None and "judge_error" in p for p in res3["parts"])
        assert len(EffectLedger(agents[0].character).records()) == before

        # the ledger is owner-stamped: another owner's row is refused
        with open(led.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"owner": {"slot": "node_a", "character_id": "someone", "version": "1"},
                                 "category": "analysis", "effect": 1.0}) + "\n")
        try:
            led.records()
            raise AssertionError("a foreign ledger row was accepted")
        except OwnershipError:
            pass
        try:
            Orchestrator(chat, agents[:2])
            raise AssertionError("two characters accepted")
        except OrchestratorError:
            pass
    finally:
        shutil.rmtree(root, ignore_errors=True)
    ok("5 end to end: each character answers only its own part; with/without differ only in the "
       "system message; effects land in each character's own owner-stamped ledger; a measured "
       "effect steers the next assignment; operator messages reach only their character; a judge "
       "failure learns nothing")


def main() -> int:
    test_posterior()
    test_planner()
    test_assign()
    test_judge()
    test_end_to_end()
    print(f"\nALL {len(PASSED)} ORCHESTRATOR CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
