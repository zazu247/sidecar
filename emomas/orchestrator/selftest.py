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
  6. measurement switches (PR 2 review): defaults change nothing; the neutral
     rewrite reaches the judge instead of the raw answers; the blindness check
     scores the judge's persona guesses; A/A pairs set the measured noise;
     samples per arm weight a row; operator-message and fallback rows are
     excluded or modelled separately; finish_reason, counts and UTC time land
     in the ledger row; bad switch values are refused
  7. inbox robustness: a half-written line is skipped, not fatal; a held
     delivery lock makes a second run deliver nothing (no double delivery)
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time

_EMOMAS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ROOT = os.path.dirname(_EMOMAS)
sys.path[:0] = [_EMOMAS, _ROOT]

from character import inbox  # noqa: E402
from character.character import SLOTS, Character, OwnershipError, read_slots  # noqa: E402
from character.embedder import FallbackEmbedder  # noqa: E402
from character.feed import Feed  # noqa: E402
from character.retriever import Retriever  # noqa: E402

from orchestrator import (Agent, ConfigError, EffectLedger, MeasureConfig, Orchestrator,  # noqa: E402
                          OrchestratorError, diagnostics, posterior)
from orchestrator.effects import (MIN_AA_ROWS, NOISE_VAR, PRIOR_MEAN, PRIOR_VAR,  # noqa: E402
                                  measured_noise_var)
from orchestrator.judge import (BLIND_SYSTEM, JUDGE_SYSTEM, NORMALISE_SYSTEM, JudgeError,  # noqa: E402
                                blindness_check, judge_pair)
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
                 judge_reply=None, finish="stop", blind_reply=None):
        self.ids = ids
        self.finish, self.blind_reply = finish, blind_reply
        self.plain_n = 0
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
        if system == NORMALISE_SYSTEM:             # neutral rewrite: the voice marker is gone
            body = user.split("Answer:\n", 1)[1]
            return "restated: " + body.replace(WRAP_MARK, "").strip(), {"finish_reason": "stop"}
        if system == BLIND_SYSTEM:
            if self.blind_reply is not None:
                return self.blind_reply, {}
            t1 = user.split("Text 1:\n", 1)[1].split("\n\nText 2:", 1)[0]
            return json.dumps({"persona": 1 if WRAP_MARK in t1 else 2}), {}
        if user.startswith("Between cycles"):
            return "Understood.", {}
        part = user.split("Your part: ", 1)[1].split("\n", 1)[0]
        if system == NEUTRAL_SYSTEM:
            self.plain_n += 1
            return f"plain answer {self.plain_n} to {part}", {"finish_reason": "stop"}
        return f"{WRAP_MARK} answer to {part}", {"finish_reason": self.finish}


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


# ---------------------------------------------------------------- 6
def _ledger_rows(agents):
    return {a.character_id: EffectLedger(a.character).records() for a in agents}


def test_measurement_switches():
    # config: defaults are PR 2's behaviour; bad values are refused
    assert MeasureConfig() == MeasureConfig.from_dict(None) == MeasureConfig.from_dict({})
    for bad in ({"samples": 0}, {"noise": "guess"}, {"operator_rows": "drop"}, {"normalise": "yes"},
                {"nope": True}):
        try:
            MeasureConfig.from_dict(bad)
            raise AssertionError(f"bad switch accepted: {bad}")
        except ConfigError:
            pass

    # weighted posterior: one row of 2 samples == two rows of 1
    assert posterior([0.3, 0.3]).var == posterior([0.3], weights=[2]).var
    # measured noise: default until MIN_AA_ROWS, then the mean square, floored
    assert measured_noise_var([{"aa_effect": 0.5}] * (MIN_AA_ROWS - 1)) == (NOISE_VAR, MIN_AA_ROWS - 1)
    nv, n_aa = measured_noise_var([{"aa_effect": 0.3}, {"aa_effect": -0.3}] * 3)
    assert abs(nv - 0.09) < 1e-12 and n_aa == 6
    assert measured_noise_var([{"aa_effect": 0.0}] * 9)[0] > 0

    # blindness check: a judge that always spots the persona scores 1.0; one that
    # always says "1" scores 0.5 (right in one order only); unreadable -> None
    ids = ["x", "y", "z"]
    assert blindness_check(ScriptedChat(ids), f"{WRAP_MARK} a", "plain b") == 1.0
    assert blindness_check(ScriptedChat(ids, blind_reply='{"persona": 1}'), "a", "b") == 0.5
    assert blindness_check(ScriptedChat(ids, blind_reply="no idea"), "a", "b") is None

    root = _tmp_root()
    try:
        agents = _agents(root)
        ids = [a.character_id for a in agents]
        target = agents[0]

        # defaults: no extra calls, new bookkeeping fields present
        chat = ScriptedChat(ids, finish="length")
        inbox.post(target.character.mem_bank, "Be brief.")
        res = Orchestrator(chat, agents, k=2, seed=0).run("Task one.", "d1")
        assert chat.calls == 1 + 1 + 6 + 6 + 1, chat.calls    # reply, split, 6 answers, 6 judge, merge
        assert not any(s in (NORMALISE_SYSTEM, BLIND_SYSTEM) for s, _ in chat.log)
        for a in agents:
            (row,) = EffectLedger(a.character).records()
            assert row["operator_messages"] == (1 if a is target else 0)
            assert row["notes"] == 2 and row["samples"] == 1 and row["category_fallback"] is False
            assert row["finish_with"] == ["length"] and row["finish_without"] == ["stop"]
            assert row["at"].endswith("Z") and "aa_effect" not in row and "blind_correct" not in row
        assert all(p["finish_with"] == ["length"] for p in res["parts"])
        assert res["diagnostics"]["truncated"] == {"with": 1.0, "without": 0.0}
        assert res["diagnostics"]["operator_rows"] == 1

        # all switches on
        m = MeasureConfig(normalise=True, blind_check=True, aa_pairs=True, samples=2,
                          noise="measured", operator_rows="exclude", skip_fallback=True)
        chat = ScriptedChat(ids)
        res = Orchestrator(chat, agents, k=0, seed=1, measure=m).run("Task two.", "d2")
        judge_users = [u for s, u in chat.log if s == JUDGE_SYSTEM]
        assert judge_users and all(WRAP_MARK not in u for u in judge_users), "raw voice reached the judge"
        assert all("restated:" in u for u in judge_users)
        # per part: 2+2 answers + 1 A/A, 5 rewrites, (2 pairs + 1 A/A) x 2 orders judge, 2 blind
        per_part = 5 + 5 + 6 + 2
        assert chat.calls == 1 + 3 * per_part + 1, chat.calls
        for p in res["parts"]:
            assert p["effect"] == 0.0, "normalised answers scored apart"   # voice gone -> same score
            assert p["blind_correct"] == 0.5, "a judge that cannot see the voice should be at chance"
            assert len(p["with_samples"]) == 2 and len(p["judged_with"]) == 2
            assert p["aa_effect"] == 0.0
        for rows in _ledger_rows(agents).values():
            last = rows[-1]
            assert last["samples"] == 2 and last["normalised"] is True and "aa_effect" in last
        assert res["measure"]["noise"] == "measured"

        # the blindness check without the rewrite: the judge always spots the voice
        chat = ScriptedChat(ids)
        res = Orchestrator(chat, agents, k=0, seed=2, measure=MeasureConfig(blind_check=True)).run("T", "d3")
        assert all(p["blind_correct"] == 1.0 for p in res["parts"])
        assert diagnostics(EffectLedger(a.character) for a in agents)["blindness"]["checks"] == 6

        # operator rows: exclude / separate; fallback rows skipped
        led = EffectLedger(agents[2].character)
        for _ in range(6):
            led.add({"category": "planning", "effect": 0.8, "operator_messages": 2})
            led.add({"category": "planning", "effect": -0.2, "operator_messages": 0})
            led.add({"category": "creative", "effect": 0.9, "category_fallback": True})
        inc = led.posterior("planning")
        exc = led.posterior("planning", MeasureConfig(operator_rows="exclude"))
        sep_msg = led.posterior("planning", MeasureConfig(operator_rows="separate"), with_messages=True)
        assert (inc.n, exc.n, sep_msg.n) == (12, 6, 6)
        assert exc.mean < 0 < inc.mean < sep_msg.mean, (exc, inc, sep_msg)
        assert led.posterior("creative", MeasureConfig(skip_fallback=True)).n == 0
        assert led.posterior("creative").n == 6

        # measured noise from A/A rows across ledgers changes the posterior width
        for a in agents:
            for v in (0.4, -0.4, 0.4, -0.4, 0.4):
                EffectLedger(a.character).add({"category": "synthesis", "effect": None, "aa_effect": v})
        orch = Orchestrator(ScriptedChat(ids), agents, k=0, measure=MeasureConfig(noise="measured"))
        aa = [r["aa_effect"] for rows in _ledger_rows(agents).values() for r in rows
              if r.get("aa_effect") is not None]
        assert len(aa) == 18 and abs(orch.noise_var() - sum(x * x for x in aa) / 18) < 1e-12
        fixed = Orchestrator(ScriptedChat(ids), agents, k=0)
        assert fixed.noise_var() == NOISE_VAR
        assert orch.posterior(ids[2], "planning").sd > fixed.posterior(ids[2], "planning").sd
    finally:
        shutil.rmtree(root, ignore_errors=True)
    ok("6 measurement switches: off = PR 2 behaviour with extra bookkeeping (message/note counts, "
       "finish_reason, UTC); rewrite hides the voice from the judge; blindness check; A/A noise; "
       "sample weighting; operator/fallback rows excluded or separate; bad values refused")


# ---------------------------------------------------------------- 7
def test_inbox_robustness():
    root = _tmp_root()
    try:
        agents = _agents(root)
        ch = agents[0].character
        os.makedirs(ch.mem_bank, exist_ok=True)
        first = inbox.post(ch.mem_bank, "First note.")
        with open(os.path.join(ch.mem_bank, inbox.INBOX_FILE), "a", encoding="utf-8") as fh:
            fh.write('{"id": "half", "at": "2026-12-0')        # a post still being written
        assert [m.id for m in inbox.unread(ch.mem_bank)] == [first.id]
        assert len(inbox.history(ch.mem_bank)) == 1

        # another run holds the lock: this run delivers nothing and makes no call
        lock = os.path.join(ch.mem_bank, inbox.LOCK_FILE)
        with open(lock, "w") as fh:
            fh.write("other run")
        chat = ScriptedChat([a.character_id for a in agents])
        assert inbox.deliver(ch, chat, "c1") == [] and chat.calls == 0
        assert [m.id for m in inbox.unread(ch.mem_bank)] == [first.id]
        # a stale lock (crashed run) is taken over
        old = time.time() - inbox.LOCK_STALE_SECONDS - 5
        os.utime(lock, (old, old))
        assert inbox.deliver(ch, chat, "c2") == ["First note."] and chat.calls == 1
        assert not os.path.exists(lock) and inbox.unread(ch.mem_bank) == []
        # a half-written ledger row does not crash the reader either
        led = EffectLedger(ch)
        led.add({"category": "analysis", "effect": 0.1})
        with open(led.path, "a", encoding="utf-8") as fh:
            fh.write('{"owner": {"slot"')
        assert len(led.records()) == 1
    finally:
        shutil.rmtree(root, ignore_errors=True)
    ok("7 inbox: a half-written line is skipped (message read whole next cycle); a held lock "
       "blocks double delivery; a stale lock is taken over; a half-written ledger row is skipped")


def main() -> int:
    test_posterior()
    test_planner()
    test_assign()
    test_judge()
    test_end_to_end()
    test_measurement_switches()
    test_inbox_robustness()
    print(f"\nALL {len(PASSED)} ORCHESTRATOR CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
