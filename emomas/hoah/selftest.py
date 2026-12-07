"""
HOAH self-test: the MCP tool contract, server (in process and over stdio),
speech and low-coherency packets, the library fallback, and Bayesian skill
cards. No model, GPU, network or database (SQLite in memory for the rows).

    python emomas/hoah/selftest.py
"""

import base64
import json
import os
import random
import shutil
import sqlite3
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
EMOMAS = os.path.dirname(HERE)
ROOT = os.path.dirname(EMOMAS)
sys.path[:0] = [EMOMAS, ROOT]

import numpy as np  # noqa: E402

from character import cards as cl  # noqa: E402
from encoders.affect import ekman  # noqa: E402
from hoah import render  # noqa: E402
from hoah.client import InProcessHoahClient, StdioHoahClient  # noqa: E402
from hoah.contract import (INPUT_SCHEMA, TOOL_NAME, HoahError, card_to_dict, check_arguments,  # noqa: E402
                           parse_response, parse_skill)
from hoah.server import HoahServer, LibraryBackend, load_skills  # noqa: E402
from hoah.skill_cards import (SkillLedger, build_skill_card, match_credit,  # noqa: E402
                              skill_seed_rows)
from hoah.source import HoahSituationSource, emotional_query  # noqa: E402

PASSED = []


def ok(name):
    PASSED.append(name)
    print(f"PASS {name}")


def _raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc:
        return True
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


CARDS = cl.load_all()
SKILLS = [parse_skill(d) for d in load_skills()]
SERVER = HoahServer(LibraryBackend())


def test_contract():
    assert TOOL_NAME == "HOAH" and set(INPUT_SCHEMA["required"]) == {"query", "slot", "draw"}
    good = {"query": "worried", "slot": "node_a", "draw": 0}
    assert check_arguments(good)["output"] == "speech"
    for bad in ({**good, "slot": "node_d"}, {**good, "draw": -1}, {**good, "draw": True},
                {**good, "query": ""}, {**good, "query": "x" * 501}, {**good, "output": "video"},
                {**good, "tier": 4}, {**good, "extra": 1}, {"slot": "node_a", "draw": 0},
                {**good, "parties": 4}, {**good, "parties": True}):
        _raises(HoahError, check_arguments, bad)
    for c in CARDS.values():                     # every library card round-trips through the payload
        back = cl.parse_card(card_to_dict(c))
        assert cl.validate_card(back) == [] and card_to_dict(back) == card_to_dict(c), c.id
    assert check_arguments(good)["parties"] == 2 and check_arguments({**good, "parties": 3})["parties"] == 3
    ok("1 HOAH contract: query + slot + draw required, output speech|packets, parties 2|3; bad arguments "
       "refused; every library card (two- and three-sided) round-trips through the payload schema")


def test_server_speech():
    cl_ = InProcessHoahClient(SERVER)
    rpc = SERVER.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert [t["name"] for t in rpc["result"]["tools"]] == [
        "HOAH", "run_character_loop", "character_loop_status", "character_log_configure", "character_log_read"]
    init = SERVER.handle({"jsonrpc": "2.0", "id": 2, "method": "initialize",
                          "params": {"protocolVersion": "2025-06-18"}})
    assert init["result"]["protocolVersion"] == "2025-06-18" and "tools" in init["result"]["capabilities"]
    assert SERVER.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    for slot in ("node_a", "node_b", "node_c"):
        q = cl.slot_queue(slot, CARDS)
        for draw in range(4):
            r = parse_response(cl_.call({"query": "calm", "slot": slot, "draw": draw}))
            assert r.card.id == cl.pick_card(q, draw).id      # same order as the library
            assert 1 <= len(r.skills) <= 2
    r = parse_response(cl_.call({"query": "I am so afraid we lose everything", "slot": "node_c", "draw": 0}))
    assert r.speech["emotion"] == "fear" and r.speech["text"].startswith(render.OPENERS["fear"])
    for s in r.card.sides.values():                          # speech is public: no private field leaks
        for f in (s.secret, s.brief, s.walk_away, s.clock_cost):
            assert f not in r.speech["text"]
    assert parse_response(cl_.call({"query": "ok", "slot": "node_c", "draw": 0})).speech["emotion"] == "neutral"
    err = SERVER.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                         "params": {"name": "HOAH", "arguments": {"query": "x", "slot": "zz", "draw": 0}}})
    assert err["result"]["isError"]
    _raises(HoahError, cl_.call, {"query": "x", "slot": "zz", "draw": 0})
    q3 = cl.slot_queue("node_c", CARDS, parties=3)           # ring mode: three-sided situations
    for draw in range(3):
        r = parse_response(cl_.call({"query": "calm", "slot": "node_c", "draw": draw, "parties": 3}))
        assert r.card.parties == 3 and r.card.id == cl.pick_card(q3, draw).id
        assert all(s.role in r.speech["text"] for s in r.card.sides.values())
    assert parse_response(cl_.call({"query": "calm", "slot": "node_c", "draw": 0})).card.parties == 2
    ok("2 HOAH speech: serves each slot's own queue in library order with 1-2 skills; the query's "
       "emotion sets the register; no secret, brief, walk-away or clock cost is spoken")


def test_packets():
    p = SERVER.call({"query": "furious about the delay", "output": "packets", "slot": "node_a", "draw": 2})
    assert set(p) == {"contract", "output", "dim", "affect_dim", "mu_max", "coherence", "packets"}
    assert p["output"] == "packets" and p["dim"] == 512 and len(p["packets"]) >= 3
    blob = json.dumps(p)
    card = cl.pick_card(cl.slot_queue("node_a", CARDS), 2)
    assert card.id not in blob and card.title not in blob     # numbers only
    for pk in p["packets"]:
        assert set(pk) == {"seq", "vector_dim", "z_out_fp16", "norm"}
    vecs = [render.decode_packet(pk) for pk in p["packets"]]
    assert all(v.shape == (512,) for v in vecs)
    sems = [v[:505] for v in vecs]
    assert render.coherence(sems) <= p["mu_max"] + 1e-3 and abs(render.coherence(sems) - p["coherence"]) < 1e-2
    assert np.allclose(vecs[0][505:], ekman("furious about the delay"), atol=1e-3)   # query packet first
    assert p == SERVER.call({"query": "furious about the delay", "output": "packets", "slot": "node_a",
                             "draw": 2})                                            # deterministic
    # a near-duplicate fact adds no packet
    plain = render.packets(card, "zzz qqq", mu_max=0.35)
    twice = render.packets(card, card.title + ". " + card.world, mu_max=0.35)
    assert len(twice["packets"]) == len(plain["packets"]) - 1, (len(twice["packets"]), len(plain["packets"]))
    _raises(HoahError, parse_response, p)                     # a match cannot play packets
    base64.b64decode(p["packets"][0]["z_out_fp16"])
    ok("3 HOAH packets: numbers only (no id, title or text), 512 = 505 semantic + 7 Ekman split-slice, "
       "mutual coherence <= mu_max, query packet first, deterministic; a match refuses packet output")


def test_stdio():
    c = StdioHoahClient([sys.executable, os.path.join(ROOT, "scripts", "hoah_server.py")], timeout=60)
    try:
        assert c.server_info.get("name") == "hoah"
        r = parse_response(c.call({"query": "so happy and hopeful", "slot": "node_b", "draw": 1}))
        assert r.card.id == cl.pick_card(cl.slot_queue("node_b", CARDS), 1).id
        assert r.speech["emotion"] == "joy"
        _raises(HoahError, c.call, {"query": "x", "slot": "node_q", "draw": 0})
        p = c.call({"query": "sad", "output": "packets", "slot": "node_b", "draw": 1})
        assert p["output"] == "packets"
    finally:
        c.close()
    _raises(HoahError, StdioHoahClient, [sys.executable, "-c", "import sys; sys.stdin.read()"], timeout=2)
    _raises(HoahError, StdioHoahClient, ["no-such-hoah-binary-xyz"])
    ok("4 HOAH over stdio: MCP handshake, tools/call, tool errors and packets work through a real "
       "subprocess; a silent or missing server fails loudly")


class _Broken:
    id = "broken"

    def __init__(self, payload=None):
        self.payload = payload

    def call(self, args):
        if self.payload is None:
            raise HoahError("down")
        return self.payload

    def close(self):
        pass


def test_fallback():
    draws = tempfile.mkdtemp(prefix="hoah_draws_")
    try:
        queues = cl.read_queues()
        src = HoahSituationSource(_Broken(), CARDS, queues, draws, log=lambda *a: None)
        c1, i1 = src.next("node_c", "calm")
        c2, i2 = src.next("node_c", "calm")
        q = cl.slot_queue("node_c", CARDS)
        assert (c1.id, c2.id) == (q[0].id, q[1].id) and i1["via"] == "library-fallback" and "down" in i1["fallback_reason"]
        bad = card_to_dict(CARDS["debt_01"])
        bad["sides"]["opener"]["reservation"] = bad["sides"]["responder"]["reservation"] = 99
        src_bad = HoahSituationSource(_Broken({"output": "speech", "speech": {"text": "hi"}, "situation": bad}),
                                      CARDS, queues, draws, log=lambda *a: None)
        c3, i3 = src_bad.next("node_c", "calm")
        assert i3["via"] == "library-fallback" and "no deal zone" in i3["fallback_reason"] and c3.id == q[2].id
        strict = HoahSituationSource(_Broken(), CARDS, queues, draws, fallback=False)
        _raises(HoahError, strict.next, "node_c", "calm")
        good = HoahSituationSource(InProcessHoahClient(SERVER), CARDS, queues, draws)
        c4, i4 = good.next("node_c", "calm")
        assert i4["via"] == "hoah" and c4.id == q[3 % len(q)].id and i4["speech"]["text"]
    finally:
        shutil.rmtree(draws, ignore_errors=True)
    ok("5 HOAH fallback: a failing HOAH or an unplayable situation (no deal zone) falls back to the "
       "slot's next library card and says why; --hoah-strict raises; draws never replay")


def test_skill_cards():
    built = 0
    pair_cards = [c for c in CARDS.values() if c.parties == 2]
    ring_cards = [c for c in CARDS.values() if c.parties == 3]
    assert ring_cards
    _raises(cl.CardError, build_skill_card, ring_cards[0], SKILLS[0])     # ring: no skill cards
    for c in pair_cards:
        for s in SKILLS:
            k = build_skill_card(c, s)
            built += 1
            assert cl.validate_card(k) == [] and k.tier == c.tier and len(k.issues) == len(c.issues) + 1
            for side in k.sides.values():
                assert sum(max(v) for v in side.points.values()) == 100
            assert k.issues[-1].name == s.lever and k.world == c.world
    assert built == len(pair_cards) * len(SKILLS)
    full = cl.parse_card(card_to_dict(CARDS["debt_01"]))
    full.issues = full.issues + [cl.Issue("extra", "an extra term both sides argue about", ["no", "yes"])]
    _raises(cl.CardError, build_skill_card, full, SKILLS[0])                  # 5 issues: no room
    assert match_credit({"agreement": False}) == 0.0
    assert match_credit({"agreement": True, "scores": {"a": {"reward": 0.2}, "b": {"reward": 0.1}}}) == 1.0
    assert match_credit({"agreement": True, "scores": {"a": {"reward": 0.2}, "b": {"reward": 0.0}}}) == 0.5
    d = tempfile.mkdtemp(prefix="hoah_ledger_")
    try:
        led = SkillLedger(d, "node_a")
        assert led.observe(SKILLS[0]) and not led.observe(SKILLS[0]) and led.observe(SKILLS[1])
        a0, b0 = led.posterior(SKILLS[0].name)
        led.update(SKILLS[0].name, 1.0)
        led.update(SKILLS[0].name, 0.5)
        led.update(SKILLS[0].name, 0.0)
        assert led.posterior(SKILLS[0].name) == (a0 + 1.5, b0 + 1.5)
        led.save()
        assert SkillLedger(d, "node_a").posterior(SKILLS[0].name) == (a0 + 1.5, b0 + 1.5)
        shutil.copytree(os.path.join(d, "node_a"), os.path.join(d, "node_b"))
        _raises(cl.CardError, SkillLedger, d, "node_b")                        # another slot's ledger
        # Thompson toward the target rate: a skill pinned near 0.5 beats one pinned near 1
        led.skills[SKILLS[0].name].update(alpha=500.0, beta=500.0)
        led.skills[SKILLS[1].name].update(alpha=999.0, beta=1.0)
        rng = random.Random(0)
        assert all(led.pick(rng) == SKILLS[0].name for _ in range(50))
        path = led.save_card(build_skill_card(CARDS["land_02"], SKILLS[0]), SKILLS[0].name)
        assert cl.load_card(path).id == f"land_02__{SKILLS[0].name}"
        # dataset rows: skill_seed roots that the master dataset accepts
        from dataset import UnifiedDatasetLoader, apply_schema
        conn = sqlite3.connect(":memory:")
        apply_schema(conn)
        rows = skill_seed_rows(build_skill_card(CARDS["land_02"], SKILLS[0]), SKILLS[0].name, (2.0, 3.0), "node_a")
        assert len(rows) == 2 and all(r.source_origin == "skill_seed" and r.parent_global_id is None for r in rows)
        UnifiedDatasetLoader(conn).insert_many(rows)
        assert conn.execute("SELECT COUNT(*) FROM emomas_master_dataset").fetchone()[0] == 2
    finally:
        shutil.rmtree(d, ignore_errors=True)
    ok(f"6 skill cards: all {built} library x skill kinds build and validate (best package 100, tier kept, "
       "lever added); Beta update c=1/0.5/0; ledger is slot-owned; Thompson picks the kind nearest 0.5; "
       "kind cards reload; skill_seed rows insert into the master dataset")


def test_source_skill_cards():
    draws = tempfile.mkdtemp(prefix="hoah_kinds_")
    try:
        src = HoahSituationSource(InProcessHoahClient(SERVER), CARDS, cl.read_queues(), draws,
                                  skill_cards=True, mix=1.0, export_rows=True, log=lambda *a: None)
        seen = []
        for _ in range(4):
            card, info = src.next("node_b", "steady")
            assert info["kind"] and card.id == f"{info['base_card']}__{info['kind']}"
            assert info["kind"] in SkillLedger(draws, "node_b").skills
            post0 = SkillLedger(draws, "node_b").posterior(info["kind"])
            post = src.observe(info, {"agreement": True, "scores": {"o": {"reward": 1}, "r": {"reward": 1}}})
            assert post == (post0[0] + 1, post0[1])
            seen.append(info["base_card"])
        q = cl.slot_queue("node_b", CARDS)
        assert seen == [c.id for c in q[:4]]                  # new base situation every draw
        assert os.path.exists(os.path.join(draws, "node_b", "hoah", "skill_rows.jsonl"))
        assert not os.path.exists(os.path.join(draws, "node_a"))
        off = HoahSituationSource(InProcessHoahClient(SERVER), CARDS, cl.read_queues(), draws,
                                  skill_cards=True, mix=0.0)
        c, info = off.next("node_c", "steady")
        assert info["kind"] is None and info["skills"] and os.path.exists(
            os.path.join(draws, "node_c", "hoah", "skills.json"))         # still learns the kinds
        assert off.observe(info, {"agreement": True}) is None
    finally:
        shutil.rmtree(draws, ignore_errors=True)
    q = emotional_query({"emotional_register": "glacial-steady", "disposition": "deadpan",
                         "preferred_emotions": ["neutral"]})
    assert q == "glacial-steady; deadpan; feeling neutral" and emotional_query({}) == "neutral"
    ok("7 source + skill cards: kinds are learned from every HOAH reply; at mix=1 each match plays a "
       "Thompson-chosen kind built on a new base situation and the result updates its Beta; rows and "
       "ledger stay in the slot's own folder; mix=0 plays HOAH's situation unchanged")


def test_loop_and_log_tools():
    import threading
    import time
    from character.feed import MAX_TEXT_CHARS, Feed
    from hoah.charlog import CharacterLog, LoggingFeed
    from hoah.loop import LoopRunner, loop_argv
    from hoah.server import ToolError

    assert loop_argv({}) == []
    assert loop_argv({"rounds": 2, "skill_cards": True, "skill_mix": 0.5, "query": "calm", "slot_a": "grace",
                      "max_turns": 6, "strict": True}) == [
        "--rounds", "2", "--hoah-query", "calm", "--skill-cards", "--skill-mix", "0.5", "--hoah-strict",
        "--max-turns", "6", "--slot_a", "grace"]
    assert loop_argv({"mode": "pairwise"}) == ["--mode", "pairwise"]
    assert loop_argv({"pairs": "c-b"}) == ["--mode", "pairwise", "--pairs", "c-b"]
    assert loop_argv({"ring": "c,a,b"}) == ["--ring", "c,a,b"]
    for bad in ({"rounds": 0}, {"rounds": "2"}, {"skill_mix": 2}, {"source": "web"}, {"oops": 1},
                {"mode": "star"}):
        _raises(ValueError, loop_argv, bad)

    gate = threading.Event()
    calls = []

    def fake_run(argv, say=print, hoah_client=None, quiet=False, **_kw):
        calls.append((argv, quiet, hoah_client is not None))
        say("cast: ...")
        gate.wait(5)
        if "--card" in argv:
            raise RuntimeError("boom")
        return {"code": 0, "stamp": "s", "matches": 1, "out_dir": "x",
                "summary": [{"match": "m1", "card": "debt_01", "situation_via": "hoah", "agreement": True,
                             "scores": {"opener": {"character": "grace", "points": 60, "utility": 0.2,
                                                   "reward": 0.2, "manipulation": {"m": 0.1}}}}]}

    logd = tempfile.mkdtemp(prefix="hoah_charlog_")
    try:
        srv = HoahServer(LibraryBackend(), charlog=CharacterLog(logd))
        srv.loop = LoopRunner(client_factory=lambda: InProcessHoahClient(srv), run_fn=fake_run,
                              log=lambda s: None)
        st = srv.call_tool("run_character_loop", {"rounds": 1})
        assert st["status"] == "running"
        _raises(ToolError, srv.call_tool, "run_character_loop", {})              # one run at a time
        assert srv.call_tool("character_loop_status", {})["status"] == "running"  # server still answers
        gate.set()
        for _ in range(100):
            if srv.call_tool("character_loop_status", {})["status"] != "running":
                break
            time.sleep(0.05)
        done = srv.call_tool("character_loop_status", {"run_id": st["run_id"]})
        assert done["status"] == "done" and done["summary"][0]["scores"]["opener"]["reward"] == 0.2
        assert "manipulation" not in done["summary"][0]["scores"]["opener"] and done["progress"] == ["cast: ..."]
        assert calls[0] == (["--rounds", "1"], True, True)                        # quiet, HOAH in process
        bad = srv.call_tool("run_character_loop", {"card": "x", "wait": True})
        assert bad["status"] == "failed" and "boom" in bad["error"]
        _raises(ToolError, srv.call_tool, "character_loop_status", {"run_id": "nope"})
        _raises(ToolError, srv.call_tool, "run_character_loop", {"rounds": "two"})
        resp = srv.handle({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                           "params": {"name": "character_log_read", "arguments": {"limit": "x"}}})
        assert resp["result"]["isError"]

        # verbose character log: off by default, then some characters, whole text
        log = srv.charlog
        long_text = "word " * (MAX_TEXT_CHARS // 2)
        feedp = os.path.join(logd, "feed.jsonl")
        lf = LoggingFeed(Feed("r1", feedp), log)
        entry = {"turn": 1, "node": "node_c", "character": "grace", "role": "x", "text": long_text,
                 "raw": "RAW " + long_text, "evaluation": "private line", "move": "offer"}
        lf.turn("m1", entry)
        assert srv.call_tool("character_log_read", {})["count"] == 0               # off by default
        cfg = srv.call_tool("character_log_configure", {"enabled": True, "characters": ["c", "van_hohenheim"]})
        assert cfg["config"]["characters"] == ["node_c", "van_hohenheim"]
        lf.turn("m1", entry)
        lf.turn("m1", {**entry, "node": "node_a", "character": "fool_of_the_endless"})   # not selected
        lf.turn("m1", {**entry, "node": "node_b", "character": "van_hohenheim", "turn": 2})
        lf.emit("reply", cycle="m1", node="node_c", character="grace", text="hello operator")
        lf.emit("match_end", match="m1")                                             # not generated text
        recs = srv.call_tool("character_log_read", {})["records"]
        assert [(r["kind"], r["character"]) for r in recs] == [
            ("turn", "grace"), ("turn", "van_hohenheim"), ("reply", "grace")]
        assert recs[0]["text"] == long_text and len(long_text) > MAX_TEXT_CHARS     # whole, not cut
        assert "raw" not in recs[0] and "thought" not in recs[0]
        srv.call_tool("character_log_configure", {"characters": ["*"], "raw": True, "thoughts": True})
        lf.turn("m2", {**entry, "node": "node_a", "character": "fool_of_the_endless"})
        r = srv.call_tool("character_log_read", {"characters": ["a"]})["records"]
        assert len(r) == 1 and r[0]["raw"].startswith("RAW") and r[0]["thought"] == "private line"
        assert srv.call_tool("character_log_read", {"match": "m1", "limit": 1})["records"][0]["kind"] == "reply"
        assert srv.call_tool("character_log_read", {"since": "2999-01-01T00:00:00Z"})["count"] == 0
        with open(feedp, encoding="utf-8") as fh:
            assert len(fh.readlines()) == 7                                        # the feed still gets all
        srv.call_tool("character_log_configure", {"enabled": False})
        lf.turn("m3", entry)
        assert srv.call_tool("character_log_read", {"match": "m3"})["count"] == 0
    finally:
        shutil.rmtree(logd, ignore_errors=True)
    ok("8 MCP loop + log tools: run_character_loop maps arguments to the loop, runs in the background "
       "(status answers meanwhile, one run at a time, failures reported); verbose logging keeps the "
       "whole generated text of all or chosen characters (ids or slots), raw/thoughts on request")


def main():
    test_contract()
    test_server_speech()
    test_packets()
    test_stdio()
    test_fallback()
    test_skill_cards()
    test_source_skill_cards()
    test_loop_and_log_tools()
    print(f"\nALL {len(PASSED)} HOAH CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
