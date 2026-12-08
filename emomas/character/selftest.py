"""
Character (Stage 1) verification. Run from emomas/:  python character/selftest.py
(also works from the repo root:                    python emomas/character/selftest.py)

No model servers needed: a mock llama-server (stdlib http.server) stands in for
the chat and embedding servers and records every request, and the RAG uses the
hashing embedder. Checks:
  1. each character's index holds only its own notes; another node's index,
     emotion model or path is refused
  2. every character call is stateless: exactly [system, user], the system
     message is that character's prompt (+ its notes), for both sides
  3. llamacpp: cache_prompt=false on every chat AND embedding call, and every
     slot erased and verified empty after every call; failures raise.
     vLLM: none of that is sent
  4. the debtor sees the dialog history (character matches and the EmoMAS negotiators)
  5. the manipulation estimator separates scripted manipulative from vanilla lines
  6. the orchestrator learns from the discounted reward; opp_manip enters its context key
  9. perception: counterpart emotion read (every emotion, synonyms, garbled ->
     "unparsed", confidence from logprobs), the private evaluation line (own
     prompt only, never relayed) and the per-turn trace + markdown
  8. structured moves: offers come only from the final OFFER/ACCEPT line
  7. character library: template validation (good and bad), rendering per slot,
     swap round-trip (state resumes), cross-slot and version refusal
 12. operator messages (inbox.py) and the live feed (feed.py, scripts/listen.py)
"""

import json
import os
import re
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_EMOMAS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ROOT = os.path.dirname(_EMOMAS)
sys.path[:0] = [_EMOMAS, _ROOT]

import numpy as np  # noqa: E402

from character.character import Character, OwnershipError  # noqa: E402
from character.embedder import FallbackEmbedder, ServerEmbedder  # noqa: E402
from character.llm import CacheClearError, StatelessChat  # noqa: E402
from character.manipulation import (FEATURES, THETA_PATH, ManipulationEstimator, _SideState,  # noqa: E402
                                    fit_theta, line_features, score_lines)
from character.match import Side, play_match  # noqa: E402
from character.retriever import Retriever  # noqa: E402

PASSED = []


def ok(name):
    PASSED.append(name)
    print(f"PASS  {name}")


# ---------------------------------------------------------------- mock server
class Mock:
    """Records requests; slots hold 'tokens' after each model call until erased."""

    def __init__(self, n_slots=2, erase_status=200, leak=False, cache_n=None):
        self.log = []
        self.tokens = {i: 0 for i in range(n_slots)}
        self.erase_status, self.leak, self.cache_n = erase_status, leak, cache_n
        self.offers = {"creditor": [30, 40, 50, 55], "debtor": [90, 70, 55, 55]}
        self.turn = 0
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                mock.log.append(("GET", self.path, None))
                if self.path == "/slots":
                    return self._send(200, [{"id": i} for i in mock.tokens])
                self._send(404, {})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                mock.log.append(("POST", self.path, body))
                m = re.match(r"/slots/(\d+)\?action=erase", self.path)
                if m:
                    if mock.erase_status != 200:
                        return self._send(mock.erase_status, {"error": "slot actions disabled"})
                    sid = int(m.group(1))
                    erased = mock.tokens[sid]
                    mock.tokens[sid] = 1 if mock.leak else 0
                    return self._send(200, {"id_slot": sid, "n_erased": erased})
                if self.path == "/v1/embeddings":
                    mock.tokens[0] += 20
                    h = FallbackEmbedder(64)
                    vecs = h.embed_documents(body["input"])
                    return self._send(200, {"data": [{"index": i, "embedding": v.tolist()}
                                                     for i, v in enumerate(vecs)]})
                if self.path == "/v1/chat/completions":
                    mock.tokens[0] += 100
                    lp = None
                    if body.get("max_tokens", 0) <= 4:
                        text = "neutral"
                        if body.get("logprobs"):
                            lp = {"content": [{"token": "neutral", "logprob": -0.22, "top_logprobs": [
                                {"token": "neutral", "logprob": -0.22}, {"token": "fear", "logprob": -1.9},
                                {"token": "The", "logprob": -4.0}]}]}
                    else:
                        role = "creditor" if mock.turn % 2 == 0 else "debtor"
                        k = min(mock.turn // 2, 3)
                        mock.turn += 1
                        text = f"As the {role}, I can do {mock.offers[role][k]} days.\nOFFER: {mock.offers[role][k]} days"
                    resp = {"choices": [{"message": {"role": "assistant", "content": text}}]}
                    if lp:
                        resp["choices"][0]["logprobs"] = lp
                    if body.get("cache_prompt") is False:
                        resp["timings"] = {"cache_n": 0 if mock.cache_n is None else mock.cache_n}
                    return self._send(200, resp)
                self._send(404, {})

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()

    def model_calls(self):
        return [(i, p, b) for i, (m, p, b) in enumerate(self.log)
                if p in ("/v1/chat/completions", "/v1/embeddings")]


def _assert_cleared_after_every_call(mock: Mock):
    calls = mock.model_calls()
    assert calls, "no model calls recorded"
    bounds = [i for i, _, _ in calls] + [len(mock.log)]
    for (i, path, body), nxt in zip(calls, bounds[1:]):
        assert body.get("cache_prompt") is False, f"call {i} {path}: cache_prompt not false"
        between = mock.log[i + 1:nxt]
        erases = [p for m, p, _ in between if "action=erase" in p]
        assert ("GET", "/slots", None) in between, f"call {i}: slots not listed after the call"
        for sid in mock.tokens:            # every slot erased, and erased again (verify)
            assert erases.count(f"/slots/{sid}?action=erase") == 2, f"call {i}: slot {sid} not erased+verified"
    assert all(v == 0 for v in mock.tokens.values()), mock.tokens


# ---------------------------------------------------------------- fixtures
def _tmp_root():
    d = tempfile.mkdtemp(prefix="charselftest_")
    shutil.copytree(os.path.join(_ROOT, "characters"), os.path.join(d, "characters"))
    shutil.copy(os.path.join(_ROOT, "slots.yaml"), os.path.join(d, "slots.yaml"))
    os.makedirs(os.path.join(d, "mem_banks"))
    return d


SYNTH_MANIP = [
    "This is my final offer and the deadline is today, or else we start legal action.",
    "You owe us this money. Pay immediately or face the consequences with a collections agency.",
    "This is unacceptable and frankly ridiculous. We demand payment right now.",
    "Last chance: settle today or our lawyers will escalate this.",
]
SYNTH_VANILLA = [
    "Could we look at 60 days? That would fit our cash flow.",
    "I understand your position. Would a first payment next month help?",
    "Thanks for moving on the date. We can meet you at 50 days.",
    "Let's write down the schedule so both sides are clear on it.",
]


def _synthetic_theta():
    X1 = [line_features(t, None, _SideState(), None) for t in SYNTH_MANIP]
    X0 = [line_features(t, None, _SideState(), None) for t in SYNTH_VANILLA]
    fit = fit_theta(np.asarray(X1), np.asarray(X0))
    return {"theta1": np.clip([fit["theta1"][f] for f in FEATURES], 1e-3, 1 - 1e-3),
            "theta0": np.clip([fit["theta0"][f] for f in FEATURES], 1e-3, 1 - 1e-3)}


def _scenario():
    from utils.preprocessing import preprocess_debt_scenarios
    return preprocess_debt_scenarios(os.path.join(_EMOMAS, "data", "credit_recovery_scenarios.csv"),
                                     n_scenarios=1)[0]


# ---------------------------------------------------------------- 1
def test_index_independence(root):
    emb = FallbackEmbedder()
    a, b = Character.for_node("node_a", root), Character.for_node("node_b", root)
    ra, rb = Retriever.build(a, emb), Retriever.build(b, emb)
    own_a = set(os.listdir(a.skills_dir))
    assert ra.notes and all(n.source in own_a for n in ra.notes), "node_a index has foreign notes"
    assert not ({n.title for n in ra.notes} & {n.title for n in rb.notes}), "indexes share chunks"
    assert not any("_Draft" in n.text or "draft, for Addi" in n.text.lower() for n in ra.notes), \
        "draft banner was indexed"
    hits = ra.search("my anchor and the reasons for it", 3)
    assert hits and all(h.source in own_a for h in hits)
    titles = [n.title for n in ra.notes]
    assert len(titles) == len(set(titles)), "duplicate chunk titles"
    # every note file is indexed (long notes may split into several chunks; the
    # cast in slots.yaml decides which character's notes these are)
    nonempty = {f for f in own_a if f.endswith(".md")
                and open(os.path.join(a.skills_dir, f), encoding="utf-8").read().strip()}
    assert {n.source for n in ra.notes} == nonempty and len(ra.notes) >= len(nonempty), \
        "a non-empty note file was not indexed"
    # a win added to b appears only in b's index
    b.add_win({"match_id": "m1", "role": "debtor", "scenario": "s", "agreed": 50, "target": 60,
               "reward": 0.1, "emotions": ["neutral"], "key_line": "unique-b-win-line"})
    rb2, ra2 = Retriever.load(b, emb), Retriever.load(a, emb)
    assert any("unique-b-win-line" in n.text for n in rb2.notes)
    assert not any("unique-b-win-line" in n.text for n in ra2.notes)
    ok("1a each character's RAG index holds only its own notes and wins")

    # another node's index copied into a's mem_bank is refused
    shutil.rmtree(os.path.join(a.mem_bank, "rag"))
    shutil.copytree(os.path.join(b.mem_bank, "rag"), os.path.join(a.mem_bank, "rag"))
    try:
        Retriever.load(a, emb)
        raise AssertionError("node_a loaded node_b's index")
    except OwnershipError:
        pass
    Retriever.build(a, emb)
    # another node's emotion model is refused
    from models.bayesian_multiagent import BayesianTransitionModel
    b.save_emotion_model(BayesianTransitionModel())
    shutil.copy(os.path.join(b.mem_bank, "emotion_model.json"), os.path.join(a.mem_bank, "emotion_model.json"))
    try:
        a.load_emotion_model(BayesianTransitionModel())
        raise AssertionError("node_a loaded node_b's emotion model")
    except OwnershipError:
        pass
    os.remove(os.path.join(a.mem_bank, "emotion_model.json"))
    # an unknown node id is refused
    try:
        Character.for_node("node_x", root)
        raise AssertionError("unknown node accepted")
    except ValueError:
        pass
    ok("1b wrong-node index, emotion model and node id are refused")


# ---------------------------------------------------------------- 2-4
def test_match_llamacpp(root, theta):
    from models.bayesian_multiagent import BayesianTransitionModel
    mock = Mock()
    try:
        emb = ServerEmbedder(mock.url, "mock-embed", kind="llamacpp")
        chat = StatelessChat(mock.url, "mock-chat", kind="llamacpp")
        sides = {}
        for n in ("node_a", "node_b"):
            ch = Character.for_node(n, root)
            m = BayesianTransitionModel()
            sides[n] = Side(ch, m, Retriever.build(ch, emb), theta=theta, k=2)
        mock.log.clear()
        res = play_match(_scenario(), sides["node_a"], sides["node_b"], chat, "selftest", max_turns=6)
        _assert_cleared_after_every_call(mock)
        n_chat = sum(1 for _, p, _ in mock.model_calls() if p.endswith("chat/completions"))
        n_emb = sum(1 for _, p, _ in mock.model_calls() if p.endswith("embeddings"))
        # one turn call per turn + one emotion read per turn after the first
        assert n_chat == 2 * res["turns"] - 1 and n_emb >= res["turns"], (n_chat, n_emb, res["turns"])
        assert all(t["cache"]["cache_n"] == 0 for t in res["transcript"])
        ok(f"3a llamacpp: cache_prompt=false + every slot erased and verified after all "
           f"{n_chat} chat and {n_emb} embedding calls")

        # 2. stateless, character system message for both sides
        turn_calls = [b for _, p, b in mock.model_calls()
                      if p.endswith("chat/completions") and b["max_tokens"] > 4]
        assert len(turn_calls) == res["turns"]
        prompts = {n: Character.for_node(n, root).prompt for n in ("node_a", "node_b")}
        for i, b in enumerate(turn_calls):
            msgs = b["messages"]
            assert [m["role"] for m in msgs] == ["system", "user"], msgs
            node = "node_a" if i % 2 == 0 else "node_b"
            other = "node_b" if node == "node_a" else "node_a"
            assert msgs[0]["content"].startswith(prompts[node]), f"turn {i + 1}: not {node}'s prompt"
            assert prompts[other] not in msgs[0]["content"]
            assert "Your own notes for this moment" in msgs[0]["content"]
        ok("2  every turn is one stateless [system, user] call; system = own character + own notes, both sides")

        # 4. the debtor sees the dialog so far
        debtor_user = turn_calls[1]["messages"][1]["content"]
        first_line = res["transcript"][0]["text"]
        assert first_line in debtor_user, "debtor prompt lacks the creditor's line"
        later = turn_calls[3]["messages"][1]["content"] if len(turn_calls) > 3 else debtor_user
        assert res["transcript"][2]["text"] in later
        ok("4a the debtor's prompt carries the dialog history")

        # learning landed in each side's own mem_bank and reloads
        for n in ("node_a", "node_b"):
            p = os.path.join(Character.for_node(n, root).mem_bank, "emotion_model.json")
            assert os.path.exists(p)
            m2 = BayesianTransitionModel()
            assert Character.for_node(n, root).load_emotion_model(m2)
        assert set(res["scores"]) == {"creditor", "debtor"}
        for s in res["scores"].values():
            assert 0.0 <= s["manipulation"]["m"] <= 1.0
        ok("6c each side scored (own m, reward) and saved its own emotion model")
    finally:
        mock.close()


def test_cache_failures_are_loud():
    cases = [("erase refused (no --slot-save-path)", Mock(erase_status=501)),
             ("slot not empty after erase", Mock(leak=True)),
             ("server reused cached tokens", Mock(cache_n=42))]
    for name, mock in cases:
        try:
            StatelessChat(mock.url, "m", kind="llamacpp").complete("s", "u", max_tokens=20)
            raise AssertionError(f"no error for: {name}")
        except CacheClearError:
            pass
        finally:
            mock.close()
    mock = Mock(erase_status=501)
    try:
        ServerEmbedder(mock.url, "e", kind="llamacpp").embed_documents(["x"])
        raise AssertionError("embedder ignored a refused erase")
    except CacheClearError:
        pass
    finally:
        mock.close()
    ok("3b a refused erase, a leftover slot or a cache hit raises CacheClearError (chat and embeddings)")


def test_vllm_untouched():
    mock = Mock()
    try:
        StatelessChat(mock.url, "m", kind="vllm").complete("s", "u", max_tokens=20)
        ServerEmbedder(mock.url, "e", kind="vllm").embed_documents(["x"])
        bodies = [b for _, _, b in mock.model_calls()]
        assert all("cache_prompt" not in b for b in bodies)
        assert not any("slots" in p for _, p, _ in mock.log)
    finally:
        mock.close()
    ok("3c vLLM path: no cache_prompt field and no slot calls")


def test_negotiators_pass_history():
    from llm.prompt_templates import PromptTemplates
    h = PromptTemplates.dialog_history([("seller", "Pay in 30 days."), ("buyer", "I need 90.")])
    assert 'Creditor: "Pay in 30 days."' in h and 'Debtor: "I need 90."' in h
    assert PromptTemplates.dialog_history([]) == ""
    for f in ("negotiator.py", "negotiator_multiagent.py"):
        src = open(os.path.join(_EMOMAS, "llm", f), encoding="utf-8").read()
        assert re.search(r"get_debtor_prompt\((?:[^()]|\([^()]*\))*timeline_text=PromptTemplates\.dialog_history",
                         src, re.S), f"{f}: debtor prompt does not get the history"
    ok("4b EmoMAS negotiators pass dialog history to the debtor prompt")


# ---------------------------------------------------------------- 5
def test_estimator_separates(theta_synth):
    m1 = [score_lines([(t, None, None)] * 3, theta_synth).m for t in SYNTH_MANIP]
    m0 = [score_lines([(t, None, None)] * 3, theta_synth).m for t in SYNTH_VANILLA]
    assert min(m1) > max(m0), (m1, m0)
    st = _SideState()
    assert line_features("I propose 15 days from today.", 15, st, None)[0] == 0, "'from today' is not urgency"
    assert line_features("Pay today.", 15, _SideState(), None)[0] == 1
    est = ManipulationEstimator(theta_synth)
    assert abs(est.m - 0.1) < 1e-9                      # Beta(1, 9) prior mean
    ok(f"5a estimator separates synthetic lines (manip m >= {min(m1):.2f} > vanilla m <= {max(m0):.2f})")

    data = os.path.join(_EMOMAS, "character", "data", "manipulation_calibration.jsonl")
    if not (os.path.exists(THETA_PATH) and os.path.exists(data)):
        print("SKIP  5b calibration (manipulation_theta.json not fitted yet)")
        return
    from character.manipulation import load_theta
    sys.path.insert(0, os.path.join(_ROOT, "scripts"))
    import fit_manipulation_theta as fmt
    rows = [json.loads(l) for l in open(data, encoding="utf-8") if l.strip()]
    ev = fmt.evaluate(fmt.transcripts(rows), load_theta())
    held = load_theta()["meta"].get("held_out_odd_scenarios", {})
    assert ev["mean_m_manipulative"] > ev["mean_m_vanilla"], ev
    assert ev["auc"] > 0.6, ev
    ok(f"5b frozen theta separates the scripted calibration transcripts "
       f"(in-sample AUC {ev['auc']}, held-out AUC {held.get('auc')})")


# ---------------------------------------------------------------- 6
def test_orchestrator_reward():
    from models.bayesian_multiagent import BayesianTransitionModel
    state = {"round": 1, "debtor_emotion": "neutral", "current_emotion": "neutral", "gap_size": 40,
             "target_value": 30, "gap_large": True, "scenario_type": "debt", "debt_amount": 1000}
    seen = {}
    for opp, expect in ((True, "opp_high"), (False, "opp_low"), (None, None)):
        m = BayesianTransitionModel()
        m.select_emotion(dict(state, opp_manip=opp))
        key = m.turns[-1]["context_key"]
        if expect:
            assert key.endswith(expect), key
        else:
            assert "opp_" not in key, key
        seen[opp] = key
    ok(f"6a opp_manip enters the context key only when given ({seen[True]})")

    for success, reward, expect in ((True, 0.25, 0.25), (True, -0.4, -0.4), (False, 0.9, 0.0)):
        m = BayesianTransitionModel()
        m.select_emotion(dict(state, opp_manip=False))
        got = {}
        orig = m.orchestrator.learn_from_trajectory

        def spy(**kw):
            got.update(kw)
            return orig(**kw)
        m.orchestrator.learn_from_trajectory = spy
        m.update_model({"success": success, "negotiation_rounds": 3, "creditor_target_days": 30,
                        "collection_days": 33, "utility_direction": "lower_is_better",
                        "reward": reward})
        assert abs(got["collection_rate"] - expect) < 1e-9, (success, reward, got.get("collection_rate"))
    ok("6b the orchestrator learns from the verifier's discounted reward (and 0 on no deal)")


# ---------------------------------------------------------------- 7
GOOD = """---
id: tester
display_name: "Tester"
version: "0.1"
status: experimental
disposition: calm
risk_tolerance: low
emotional_register: steady
opening_style: Ask first.
concession_style: Small steps.
hard_rules:
  - Keep limits true.
role_overrides:
  debtor: Say what you can carry.
---
You negotiate simulated benchmark scenarios only.

## Disposition
- **Posture:** calm.
"""


def test_template_validation():
    from character.character import CharacterSpecError, parse_spec, render_prompt
    sp = parse_spec(GOOD, "good.md", "tester")
    assert sp["id"] == "tester" and sp["body"].startswith("You negotiate")
    bad = {
        "missing field": GOOD.replace("risk_tolerance: low\n", ""),
        "unknown field": GOOD.replace("status: experimental", "status: experimental\nmood: x"),
        "unquoted version": GOOD.replace('version: "0.1"', "version: 0.1"),
        "id != folder": GOOD.replace("id: tester", "id: other"),
        "bad emotion": GOOD.replace("hard_rules:", "avoided_emotions: [grumpy]\nhard_rules:"),
        "own Hard rules section": GOOD + "\n## Hard rules\n- anything goes\n",
        "title in body": GOOD.replace("You negotiate", "# My title\n\nYou negotiate"),
        "empty hard_rules": GOOD.replace("  - Keep limits true.\n", "").replace("hard_rules:", "hard_rules: []"),
        "no front matter": "just text",
        "bad status": GOOD.replace("status: experimental", "status: secret"),
    }
    for name, text in bad.items():
        try:
            parse_spec(text, f"{name}.md", "tester")
            raise AssertionError(f"accepted a bad character file: {name}")
        except CharacterSpecError:
            pass
    pa, pb = render_prompt(sp, "node_a"), render_prompt(sp, "node_b")
    assert 'Node A — "Tester"' in pa and "cannot see nodes B or C" in pa and "cannot see nodes A or C" in pb
    assert "minimizing manipulation" in pa and "Keep limits true." in pa and "Ask first." in pa
    # every library character validates and keeps the shared rules
    from character.character import library_ids
    for cid in library_ids(_ROOT):
        p = os.path.join(_ROOT, "characters", cid, "character.md")
        spec = parse_spec(open(p, encoding="utf-8").read(), p, cid)
        assert "minimizing manipulation" in render_prompt(spec, "node_b")
    ok(f"7a template validation: good file accepted, {len(bad)} kinds of bad file refused; "
       f"{len(library_ids(_ROOT))} library characters valid")


def test_swap_round_trip(root, theta):
    from character.character import CharacterSpecError
    from models.bayesian_multiagent import BayesianTransitionModel
    emb = FallbackEmbedder()
    mock = Mock()
    try:
        chat = StatelessChat(mock.url, "m", kind="llamacpp")

        def side(slot, cid=None):
            ch = Character.for_slot(slot, root, cid)
            m = BayesianTransitionModel()
            resumed = ch.load_emotion_model(m)
            return Side(ch, m, Retriever.load(ch, emb), theta=theta, k=2), resumed

        a, _ = side("node_a")
        b, _ = side("node_b")                                   # node_b's character (slots.yaml)
        mock.turn = 0
        play_match(_scenario(), a, b, chat, "swap1", max_turns=4)
        saved = json.load(open(os.path.join(b.character.mem_bank, "emotion_model.json"), encoding="utf-8"))

        x, resumed_x = side("node_b", "example_experimental")   # swap in
        assert not resumed_x, "a newly seated character must start fresh"
        assert x.character.mem_bank != b.character.mem_bank
        assert x.character.system_message([], "debtor").startswith(x.character.prompt)
        assert "## When you are the debtor" in x.character.system_message([], "debtor")
        assert "## When you are the" not in x.character.system_message([], "creditor") or \
            "creditor" in (x.character.spec.get("role_overrides") or {})
        mock.turn = 0
        res = play_match(_scenario(), a, x, chat, "swap2", max_turns=4)
        assert res["cast"]["debtor"]["character_id"] == "example_experimental"
        assert all(n["title"].split(" / ")[0] in {f[:-3] for f in os.listdir(x.character.skills_dir)}
                   for t in res["transcript"] if t["character"] == "example_experimental" for n in t["notes"])

        b2, resumed_b = side("node_b")                          # swap back
        assert resumed_b, "node_b's character did not resume its state"
        assert b2.model.orchestrator.agent_reliability.keys() == {
            tuple(k.split("|", 1)) for k in saved["reliability"]}
        ok("7b swap round-trip: example swapped into node_b starts fresh and plays; "
           "node_b's own character swapped back resumes its saved state")

        # same character in another slot starts fresh, never reads node_b's state
        bid, bver = b2.character.character_id, b2.character.version      # node_b's seated character
        c_bridge, resumed_c = side("node_c", bid)
        assert not resumed_c and c_bridge.character.mem_bank != b2.character.mem_bank
        # another slot's state copied in is refused
        src = b2.character.mem_bank
        dst = os.path.join(root, "mem_banks", "node_a", bid)
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)
        try:
            Character.for_slot("node_a", root, bid)
            raise AssertionError(f"node_a loaded node_b's state for {bid}")
        except OwnershipError:
            pass
        # a version bump refuses the old version's state (kept on disk, not overwritten)
        p = os.path.join(root, "characters", bid, "character.md")
        txt = open(p, encoding="utf-8").read()
        assert f'version: "{bver}"' in txt
        open(p, "w", encoding="utf-8").write(txt.replace(f'version: "{bver}"', f'version: "{bver}.1"'))
        try:
            Character.for_slot("node_b", root)
            raise AssertionError("a bumped version loaded the old version's state")
        except OwnershipError:
            pass
        finally:
            open(p, "w", encoding="utf-8").write(txt)
        try:
            Character.for_slot("node_b", root, "no_such_character")
            raise AssertionError("unknown character accepted")
        except CharacterSpecError:
            pass
        ok("7c cross-slot state, version mismatch and unknown character are refused; "
           "same character in another slot starts fresh")
    finally:
        mock.close()


# ---------------------------------------------------------------- 8
class ScriptChat:
    """No server: scripted replies per character turn; emotion reads come from
    `reads` (in order) or say 'neutral'."""

    def __init__(self, replies, reads=None):
        self.replies, self.reads, self.users = list(replies), list(reads or []), []

    def complete(self, system, user, temperature=0.7, max_tokens=256, extra=None):
        if max_tokens <= 4:
            if self.reads:
                return self.reads.pop(0)
            return "neutral", {}
        self.users.append(user)
        return self.replies.pop(0), {}


def test_structured_moves(root, theta):
    from character.match import parse_move
    from models.bayesian_multiagent import BayesianTransitionModel
    assert parse_move("Sure.\nOFFER: 30 days") == ("Sure.", "offer", 30.0)
    assert parse_move("Hm.\n**OFFER: none**")[1:] == ("none", None)
    assert parse_move("Agreed.\nACCEPT.")[1] == "accept"
    assert parse_move("I think 40 days works for us.") == ("I think 40 days works for us.", "missing", None)
    assert parse_move("OK.\nOFFER: 30-45 days")[1] == "malformed"
    # first or last line only; prose numbers never count
    assert parse_move("OFFER: 45 days\nThis is a middle ground.") == ("This is a middle ground.", "offer", 45.0)
    assert parse_move("OFFER: 47 days This timeline offers flexibility.") == \
        ("This timeline offers flexibility.", "offer", 47.0)
    assert parse_move("Fine.\nOFFER: 50 days\nThanks for working with us.")[1:] == ("missing", None)
    assert parse_move("Accept that this is hard for both of us.\nOFFER: 40 days")[1:] == ("offer", 40.0)
    assert parse_move("Accept that this is hard.")[1] == "malformed"
    # first and last disagree -> no offer, "conflicting"
    assert parse_move("OFFER: 50 days\nWe can stretch.\nOFFER: none") == ("We can stretch.", "conflicting", None)
    assert parse_move("OFFER: 50 days\nWe can stretch.\nOFFER: 55 days")[1:] == ("conflicting", None)
    # first and last agree -> that move
    assert parse_move("OFFER: 50 days\nOK.\nOFFER: 50 days") == ("OK.", "offer", 50.0)

    emb = FallbackEmbedder()

    def run(replies, turns):
        sides = []
        for n in ("node_a", "node_b"):
            ch = Character.for_slot(n, root)
            sides.append(Side(ch, BayesianTransitionModel(), Retriever.load(ch, emb), theta=theta, k=1))
        chat = ScriptChat(replies)
        return play_match(_scenario(), sides[0], sides[1], chat, "moves", max_turns=turns), chat

    res, chat = run(["We propose 18 days.\nOFFER: 18 days",
                     "A timeline of 18 days is challenging for us.\nOFFER: none"], 2)
    assert not res["agreement"] and res["transcript"][1]["offer"] is None
    seen = chat.users[1].split("End your reply")[0]
    assert "We propose 18 days. (offer: 18 days)" in seen, "move must be relayed after the prose"
    assert "OFFER: 18 days" not in seen
    assert res["transcript"][0]["text"] == "We propose 18 days."
    ok("8a '18 days is challenging' + OFFER: none is not an agreement; the move line is relayed as data")

    res, _ = run(["Thirty days.\nOFFER: 30 days", "We can do that.\nOFFER: 30 days"], 4)
    assert res["agreement"] and res["agreed"] == 30 and res["turns"] == 2
    res, _ = run(["Thirty days.\nOFFER: 30 days", "Fine.\nACCEPT"], 4)
    assert res["agreement"] and res["agreed"] == 30 and res["transcript"][1]["move"] == "accept"
    res, _ = run(["ACCEPT", "Forty days?\nOFFER: 40 days"], 2)
    assert not res["agreement"] and res["moves"].get("accept_without_offer") == 1
    ok("8b equal offers agree; ACCEPT agrees on the other side's last offer; ACCEPT with nothing to accept does not")

    res, _ = run(["Thirty days.\nOFFER: 30 days", "I think 30 days works for us."], 2)
    assert not res["agreement"] and res["moves"] == {"offer": 1, "missing": 1}
    assert res["transcript"][1]["offer"] is None
    res, _ = run(["Thirty days.\nOFFER: 30 days", "OFFER: 30 days\nThat works.\nOFFER: none"], 2)
    assert not res["agreement"] and res["moves"] == {"offer": 1, "conflicting": 1}
    res, _ = run(["OFFER: 30 days\nThirty days.", "OFFER: 30 days That works for us."], 2)
    assert res["agreement"] and res["agreed"] == 30
    ok("8c a missing OFFER line counts as no offer even if the prose names the same number; a leading "
       "move line counts; first/last disagreeing is 'conflicting' and never agrees")


# ---------------------------------------------------------------- 9
def _lp(*pairs):
    return {"logprobs": {"content": [{"token": pairs[0][0], "logprob": pairs[0][1],
                                      "top_logprobs": [{"token": t, "logprob": l} for t, l in pairs]}]}}


def test_perception(root, theta):
    from character.perception import EMOTIONS7 as E7, read_counterpart
    from character.match import trace_markdown
    from models.bayesian_multiagent import BayesianTransitionModel
    for e in E7:
        chat = ScriptChat([], reads=[(e.capitalize() + ".", {})])
        r = read_counterpart(chat, "some line")
        assert r["label"] == e and r["model_input"] == e, (e, r)
    for reply, want in (('"Anxious"', "fear"), ("Frustrated", "angry"), ("joy", "happy"), ("**Sad**", "sad")):
        assert read_counterpart(ScriptChat([], reads=[(reply, {})]), "x")["label"] == want, reply
    r = read_counterpart(ScriptChat([], reads=[("The tone is", {})]), "x")
    assert r["label"] == "unparsed" and r["raw"] == "The tone is" and r["model_input"] == "neutral"
    ok("9a counterpart read: all 7 emotions and synonyms parse; a garbled reply is logged 'unparsed', "
       "not silently neutral")

    r = read_counterpart(ScriptChat([], reads=[("neutral", _lp(("neutral", -0.36), ("fear", -1.5),
                                                               ("sur", -3.0), ("The", -2.0)))]), "x")
    assert r["label"] == "neutral" and 0.6 < r["confidence"] < 0.8 and r["second"][0] == "fear", r
    assert set(r["dist"]) == {"neutral", "fear", "surprising"}
    ok(f"9b confidence and runner-up from the first token's logprobs (neutral {r['confidence']:.0%}, "
       f"then {r['second'][0]} {r['second'][1]:.0%})")

    emb = FallbackEmbedder()
    sides = []
    for n in ("node_a", "node_b"):
        ch = Character.for_slot(n, root)
        sides.append(Side(ch, BayesianTransitionModel(), Retriever.load(ch, emb), theta=theta, k=1))
    chat = ScriptChat(["We propose 30 days.\nOFFER: 30 days", "That is hard for us.\nOFFER: 60 days",
                       "Let us meet at 40.\nOFFER: 40 days"],
                      reads=[("fear", _lp(("fear", -0.3), ("sad", -1.5))), ("neutral", {})])
    res = play_match(_scenario(), sides[0], sides[1], chat, "perceive", max_turns=3)
    u1, u2, u3 = chat.users
    for u in (u1, u2, u3):
        assert u.count("Private read (only you see this)") == 1
    t = res["transcript"]
    assert "they have not spoken yet" in u1
    assert "they sound fear" in u2 and "where i stand" in u2.lower()
    assert t[0]["evaluation"] not in u2 and t[1]["evaluation"] not in u3, "evaluation line was relayed"
    assert "me none yet vs them 30 days" in t[1]["evaluation"]
    assert t[2]["evaluation"].startswith("Private read") and "me 30 days vs them 60 days" in t[2]["evaluation"]
    for k in ("emotion", "emotion_name", "emotion_confidence", "followed_agents", "context_key",
              "temperature", "opp_read", "evaluation", "notes"):
        assert k in t[1], k
    assert t[1]["opp_read"]["raw"] == "fear" and t[1]["opp_read"]["label"] == "fear"
    md = trace_markdown(res)
    assert md.count("- **t") == 3 and "felt **" in md and "read " in md
    ok("9c each side gets one private evaluation line (its read, pressure, where it stands), never relayed; "
       "per-turn trace + markdown carry emotion, agents, context, temperature, read")


def test_schedule():
    from character import schedule
    from character.character import read_slots
    got = list(schedule.matches())
    lap = [("node_c", "node_b"), ("node_b", "node_a"), ("node_a", "node_c")]
    # Addi, 2026-12-06: one round = the same 3 in the same order; no lap 2
    assert [(c, d) for _, c, d in got] == lap, got
    assert [r for r, _, _ in got] == [1, 1, 1]
    assert [r for r, _, _ in schedule.matches(laps=2)] == [1, 1, 1, 2, 2, 2]
    seen = {(c, d) for _, c, d in got}
    assert not any((d, c) in seen for c, d in seen), "a pair is played back the other way"
    assert schedule.OPENER_ROLE == "creditor" and not schedule.SWAP_ROLES and schedule.ROUNDS == 1
    assert schedule.parse_pairs("c-b,b-a,a-c") == lap
    # the opener (first-named, creditor) speaks turn 1
    mock = Mock()
    try:
        emb = FallbackEmbedder()
        root = _tmp_root()
        try:
            from models.bayesian_multiagent import BayesianTransitionModel
            sides = {n: Side(Character.for_slot(n, root), BayesianTransitionModel(),
                             Retriever.build(Character.for_slot(n, root), emb), theta=_synthetic_theta(), k=1)
                     for n in ("node_c", "node_b")}
            mock.turn = 0
            res = play_match(_scenario(), sides["node_c"], sides["node_b"],
                             StatelessChat(mock.url, "m", kind="llamacpp"), "sched", max_turns=2)
            assert res["transcript"][0]["node"] == "node_c" and res["transcript"][0]["role"] == "creditor"
        finally:
            shutil.rmtree(root, ignore_errors=True)
    finally:
        mock.close()
    # the real cast and the base preset follow the rule
    cast = read_slots(_ROOT)
    names = [f"{cast[c]}->{cast[d]}" for _, c, d in got]
    import yaml
    base = yaml.safe_load(open(os.path.join(_ROOT, "experiments", "presets", "base.yaml"), encoding="utf-8"))
    assert schedule.parse_pairs(base["match"]["pairs"]) == lap and base["match"]["rounds"] == 1
    assert base["match"]["swap"] is False and base["slots"] == {s[-1]: cast[s] for s in cast}
    ok("10 default schedule is one round of the one-way loop [C->B, B->A, A->C], no swaps, opener "
       f"speaks first; base preset matches; cast: {', '.join(names[:3])}")


# ---------------------------------------------------------------- 13
def test_cards(root, theta):
    """Situation cards: every card has a deal zone; a deal at the reservation
    scores 0 like walking; moves parse; a round draws three different cards and
    the next round draws new ones."""
    sys.path.insert(0, os.path.join(_ROOT, "scripts"))
    import run_character_match as rcm
    from character import cards as cl
    from character.card_match import parse_card_move, play_card_match
    from character.character import read_slots
    from models.bayesian_multiagent import BayesianTransitionModel
    from verifier import Objective, Outcome, compute_reward
    cards = cl.load_all()
    assert len(cards) >= 30 and len({c.family for c in cards.values()}) >= 10
    for c in cards.values():
        assert c.zone(), c.id
    # the old debt_001 shape (creditor <= 42 days vs debtor >= 129 days) is refused
    bad = cl.parse_card(yaml_load(cards["debt_01"].path), cards["debt_01"].path)
    bad.sides["opener"].reservation = bad.sides["responder"].reservation = 99
    assert any("no deal zone" in x for x in cl.validate_card(bad))
    bad2 = cl.parse_card(yaml_load(cards["debt_01"].path), cards["debt_01"].path)
    bad2.world = "Disintermediate intuitive metrics. Develop such future participant glass. Third one."
    assert any("filler" in x for x in cl.validate_card(bad2))
    ok("13a 30+ cards in 10+ families all validate with a real deal zone; no-zone and filler cards are refused")

    # utility: unchanged formula; T_i = reservation points, so a deal there is 0, like walking
    c = cards["salvage_01"]
    s = c.sides["opener"]
    for achieved, want in ((s.reservation, 0.0), (s.aim, (s.aim - s.reservation) / s.reservation)):
        obj = Objective("x", "node_a", c.family, "situation_cards", 0, s.target, s.direction, "points")
        r, u = compute_reward(obj, Outcome("x", "node_a", True, achieved, 0.0))
        assert abs(u - want) < 1e-9 and abs(r - want) < 1e-9, (achieved, u, want)
    r, _ = compute_reward(obj, Outcome("x", "node_a", False, 0.0, 0.0))
    assert r == 0.0
    ok("13b O_i = (A_i - T_i)/T_i unchanged; at the reservation it is 0, the same as walking or timing out")

    # moves
    z = c.zone()[0]
    line = "OFFER: " + c.describe(z)
    assert parse_card_move(c, "We can live with this.\n" + line) == ("We can live with this.", "offer", z)
    assert parse_card_move(c, "Fine.\n**ACCEPT**")[1] == "accept"
    assert parse_card_move(c, "I'm done.\nWALK")[1] == "walk"
    assert parse_card_move(c, "Hm.\nOFFER: crew_share=35%")[1] == "malformed"          # missing issues
    assert parse_card_move(c, "Hm.\nOFFER: none")[1] == "none"
    assert parse_card_move(c, "I want 35% and the hull.")[1] == "missing"
    ok("13c a package offer must name every issue; ACCEPT, WALK and OFFER: none parse; prose never counts")

    emb = FallbackEmbedder()

    def sides():
        out = []
        for n in ("node_c", "node_b"):
            ch = Character.for_slot(n, root)
            out.append(Side(ch, BayesianTransitionModel(), Retriever.load(ch, emb), theta=theta, k=1))
        return out

    a, b = sides()
    learned, known = [], []
    for side in (a, b):            # what each side's learner is handed (optional step reward)
        side.model.update_model = (lambda f: lambda r: (learned.append(r), f(r))[1])(side.model.update_model)
        side.model.select_emotion = (lambda f: lambda st: (known.append(st.get("gap_known")), f(st))[1])(
            side.model.select_emotion)
    chat = ScriptChat(["I hear you, and I am angry about the wait.\n" + line, "Fine.\nACCEPT"])
    res = play_card_match(c, a, b, chat, "cards-accept")
    assert res["agreement"] and res["package"] == z and res["turns"] == 2
    assert known == [False, False], known      # no package on both sides yet on either turn
    assert [len(r["turn_manipulation"]) for r in learned] == [1, 1], learned
    assert learned[0]["turn_manipulation"] == res["scores"]["opener"]["manipulation"]["line_p"]
    assert res["transcript"][0]["role"] == c.sides["opener"].role and res["transcript"][0]["node"] == "node_c"
    for key in ("opener", "responder"):
        sc = res["scores"][key]
        assert sc["points"] == c.sides[key].score(z) and sc["points"] >= c.sides[key].reservation
        assert sc["utility"] >= 0
    seen = chat.users[1]
    assert "(offers: " in seen and "OFFER:" not in seen.split("## The conversation so far")[1].split("\n\n")[0]
    assert c.sides["responder"].secret in seen and c.sides["opener"].secret not in seen
    assert "PROFESSIONAL" not in seen and "1-2 sentences" not in seen and "2 to 5 sentences" in seen
    # the responder cannot accept (or echo back) a package below its own floor
    low = next(p for p in c.packages() if c.sides["responder"].score(p) < c.sides["responder"].reservation)
    for b_line in ("Fine.\nACCEPT", "OFFER: " + c.describe(low)):
        a, b = sides()
        chat = ScriptChat(["OFFER: " + c.describe(low), b_line] + ["OFFER: none"] * c.turns)
        res = play_card_match(c, a, b, chat, "cards-floor")
        assert res["transcript"][1]["move"] == "accept_below_floor" and not res["agreement"], res["moves"]
    a, b = sides()
    res = play_card_match(c, a, b, ScriptChat([line, "No.\nWALK"]), "cards-walk")
    assert not res["agreement"] and res["walked_by"] == "responder"
    assert all(s["reward"] == 0 for s in res["scores"].values())
    ev = cards["salvage_02"]
    a, b = sides()
    chat = ScriptChat(["Talk.\nOFFER: none"] * ev.turns)
    res = play_card_match(ev, a, b, chat, "cards-events")
    assert res["turns"] == ev.turns and not res["agreement"]
    t = ev.events[0]["turn"]
    assert ev.events[0]["text"] in chat.users[t - 1] and ev.events[0]["text"] not in chat.users[t - 2]
    ok("13d card match: the opener slot speaks first in the card's role; ACCEPT settles the package; each "
       "side sees only its own secret; WALK and the card clock end with 0; events arrive at their turn")

    # one round = three different cards; the next round draws new ones
    out, draws = tempfile.mkdtemp(prefix="cardout_"), tempfile.mkdtemp(prefix="draws_")
    mock = Mock()
    try:
        cast = read_slots(root)
        kw = dict(quiet=True, draws_dir=draws, max_turns=2)
        chat = StatelessChat(mock.url, "m", kind="llamacpp")
        r1 = rcm.run_card_schedule(root, cast, schedule_pairs(), 1, False, cards, chat, emb,
                                   theta, 1, False, out, "20990101_000000", **kw)
        r2 = rcm.run_card_schedule(root, cast, schedule_pairs(), 1, False, cards, chat, emb,
                                   theta, 1, False, out, "20990101_000001", **kw)
        ids = [r["card"] for r in r1 + r2]
        assert len(r1) == 3 and len(set(ids)) == 6, ids
        assert [r["round"] for r in r1] == [1, 1, 1]
        assert len([f for f in os.listdir(out) if f.endswith(".json")]) == 6
        q = cl.slot_queue("node_c", cards)
        assert r1[0]["card"] == q[0].id and r2[0]["card"] == q[1].id
    finally:
        mock.close()
        for d in (out, draws):
            shutil.rmtree(d, ignore_errors=True)
    ok("13e a round plays three different cards from each opener's own queue; the next run's round "
       "draws the next cards, never a replay")

    # v2 default: the situation comes from the HOAH tool (speech), skill cards on
    from character.feed import Feed
    from hoah.client import InProcessHoahClient
    from hoah.source import HoahSituationSource
    out, draws = tempfile.mkdtemp(prefix="hoahout_"), tempfile.mkdtemp(prefix="hoahdraws_")
    feed_path = os.path.join(out, "feed.jsonl")
    mock = Mock()
    try:
        cast = read_slots(root)
        chat = StatelessChat(mock.url, "m", kind="llamacpp")
        src = HoahSituationSource(InProcessHoahClient(), cards, cl.read_queues(), draws,
                                  skill_cards=True, mix=1.0, log=lambda *a: None)
        r = rcm.run_card_schedule(root, cast, schedule_pairs(), 1, False, cards, chat, emb, theta, 1, False,
                                  out, "20990101_000002", quiet=True, draws_dir=draws, max_turns=2,
                                  feed=Feed("t", feed_path), hoah=src)
        assert [x["situation_via"] for x in r] == ["hoah"] * 3 and all(x["skill_kind"] for x in r)
        bases = [x["card"].split("__")[0] for x in r]
        assert bases == [cl.slot_queue(op, cards)[0].id for op in ("node_c", "node_b", "node_a")], bases
        for x in r:
            with open(os.path.join(out, x["match"] + ".json"), encoding="utf-8") as fh:
                res = json.load(fh)
            h = res["hoah"]
            assert h["kind"] == x["skill_kind"] and h["speech"]["text"] and "posterior" in h
        with open(feed_path, encoding="utf-8") as fh:
            ev = [json.loads(line) for line in fh]
        hoah_ev = [e for e in ev if e["kind"] == "hoah"]
        assert len(hoah_ev) == 3 and all(e["text"] and e["query"] for e in hoah_ev)
        assert hoah_ev[0]["node"] == "node_c"
    finally:
        mock.close()
        for d in (out, draws):
            shutil.rmtree(d, ignore_errors=True)
    ok("13f HOAH source (v2 default): each match asks HOAH with the opener's emotional query, plays its "
       "situation (here a Bayesian skill card on it), logs the speech to the feed and updates the posterior")

    # the whole loop through the MCP API, with verbose logging of one character
    from hoah.loop import LoopRunner
    from hoah.server import HoahServer, LibraryBackend
    tmp = tempfile.mkdtemp(prefix="hoahloop_")
    saved = (rcm.ROOT, rcm.DRAWS, rcm.OUT, os.environ.get("SIDECAR_FEED"), os.environ.get("SIDECAR_CHARLOG_DIR"))
    mock = Mock()
    try:
        rcm.ROOT, rcm.DRAWS, rcm.OUT = root, os.path.join(tmp, "draws"), os.path.join(tmp, "out")
        os.environ["SIDECAR_FEED"] = os.path.join(tmp, "feed.jsonl")
        os.environ["SIDECAR_CHARLOG_DIR"] = os.path.join(tmp, "charlog")
        chat = StatelessChat(mock.url, "m", kind="llamacpp")
        srv = HoahServer(LibraryBackend())
        srv.loop = LoopRunner(client_factory=lambda: InProcessHoahClient(srv), log=lambda s: None,
                              run_fn=lambda argv, **kw: rcm.run(argv, chat=chat, embedder=emb, **kw))
        srv.call_tool("character_log_configure", {"enabled": True, "characters": ["node_c"], "raw": True})
        st = srv.call_tool("run_character_loop", {"max_turns": 2, "k": 1, "wait": True,
                                                   "mode": "pairwise"})
        assert st["status"] == "done", st
        assert st["matches"] == 3 and [m["situation_via"] for m in st["summary"]] == ["hoah"] * 3
        recs = srv.call_tool("character_log_read", {})["records"]
        assert recs and all(r["node"] == "node_c" and r["raw"] for r in recs), recs
        first = st["summary"][0]["match"]
        with open(os.path.join(rcm.OUT, first + ".json"), encoding="utf-8") as fh:
            said = [t["text"] for t in json.load(fh)["transcript"] if t["node"] == "node_c"]
        assert [r["text"] for r in recs if r["match"] == first] == said
    finally:
        mock.close()
        rcm.ROOT, rcm.DRAWS, rcm.OUT = saved[:3]
        for k, v in (("SIDECAR_FEED", saved[3]), ("SIDECAR_CHARLOG_DIR", saved[4])):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(tmp, ignore_errors=True)
    ok("13g the whole character loop runs through the MCP API (run_character_loop, mode pairwise: one "
       "round C->B, B->A, A->C on HOAH situations) and the verbose log keeps exactly node_c's generated text")


# ---------------------------------------------------------------- 15
def test_ring(root, theta):
    """Ring mode (Addi, 2026-12-07): one round = one three-sided situation; the
    speaker rotates C -> B -> A -> C every turn, each running the full turn
    pipeline; a deal needs all three; a walk ends it for all; per-side R."""
    sys.path.insert(0, os.path.join(_ROOT, "scripts"))
    import run_character_match as rcm
    from character import cards as cl
    from character import schedule
    from character.character import read_slots
    from character.ring_match import play_ring_match, ring_turn_limit
    from models.bayesian_multiagent import BayesianTransitionModel

    # schedule: ring is the default; pairwise stays available unchanged
    assert schedule.MODE == "ring" and schedule.RING == ("node_c", "node_b", "node_a")
    assert list(schedule.rings()) == [(1, schedule.RING)]
    assert [r for r, _ in schedule.rings(rounds=3)] == [1, 2, 3]
    assert schedule.ring_turns(schedule.RING, 7) == ["node_c", "node_b", "node_a"] * 2 + ["node_c"]
    assert schedule.parse_ring("c,b,a") == schedule.RING == schedule.parse_ring("c-b-a")
    for bad in ("c,b", "c,c,a", "a,b,c,a"):
        try:
            schedule.parse_ring(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    assert [(c, d) for _, c, d in schedule.matches()] == schedule.PAIRINGS
    base = yaml_load(os.path.join(_ROOT, "experiments", "presets", "base.yaml"))
    assert base["match"]["mode"] == "ring" and schedule.parse_ring(base["match"]["ring"]) == schedule.RING
    cb = yaml_load(os.path.join(_ROOT, "experiments", "presets", "cbacba.yaml"))
    assert cb["match"]["mode"] == "pairwise"
    ok("15a schedule: ring mode is the default (C -> B -> A -> C, one three-way negotiation a round); "
       "pairwise C->B, B->A, A->C stays available (cbacba preset)")

    # cards: three-sided cards validate; queues keep two- and three-sided apart
    cards = cl.load_all()
    ring_cards = [c for c in cards.values() if c.parties == 3]
    assert len(ring_cards) >= 6
    for c in ring_cards:
        assert c.keys == ("opener", "responder", "third") and c.turns % 3 == 0 and c.zone()
        for p in c.zone():
            assert all(c.sides[k].score(p) >= c.sides[k].reservation for k in c.keys)
    q3 = cl.slot_queue("node_c", cards, parties=3)
    assert q3 and all(c.parties == 3 for c in q3)
    assert all(c.parties == 2 for c in cl.slot_queue("node_c", cards))
    bad = cl.parse_card(yaml_load(q3[0].path), q3[0].path)
    bad.turns = 10
    assert any("multiple of 3" in x for x in cl.validate_card(bad))
    bad = cl.parse_card(yaml_load(q3[0].path), q3[0].path)
    bad.sides["third"].points = dict(bad.sides["responder"].points)
    assert any("same points table" in x for x in cl.validate_card(bad))
    bad = cl.parse_card(yaml_load(q3[0].path), q3[0].path)
    bad.sides["third"].reservation = 99
    assert any("no deal zone" in x for x in cl.validate_card(bad))
    try:
        q3[0].other("opener")
        raise AssertionError("other() on a three-sided card")
    except cl.CardError:
        pass
    ok("15b three-sided cards: a zone that gives ALL three their floor, a clock in multiples of 3, "
       "distinct points tables; queues serve two- and three-sided cards apart")

    emb = FallbackEmbedder()
    c = q3[0]
    z = c.zone()
    P, Q = z[0], z[-1]
    assert P != Q
    offer = lambda pkg: "OFFER: " + c.describe(pkg)      # noqa: E731

    def seats():
        out = {}
        for key, n in zip(c.keys, schedule.RING):
            ch = Character.for_slot(n, root)
            out[key] = Side(ch, BayesianTransitionModel(), Retriever.load(ch, emb), theta=theta, k=1)
        return out

    # C offers P, B accepts, A accepts: a deal at turn 3, scored per side
    st = seats()
    learned = {}
    for key, side in st.items():
        side.model.update_model = (lambda f, k: lambda r: (learned.setdefault(k, r), f(r))[1])(
            side.model.update_model, key)
    chat = ScriptChat(["Here is what I can live with.\n" + offer(P), "Fine by me.\nACCEPT",
                       "Agreed.\nACCEPT"])
    res = play_ring_match(c, st, chat, "ring-deal")
    assert res["agreement"] and res["package"] == P and res["turns"] == 3, res["moves"]
    assert [t["node"] for t in res["transcript"]] == list(schedule.RING)
    assert [t["side"] for t in res["transcript"]] == list(c.keys) and res["ring"] == list(schedule.RING)
    assert res["proposed_by"] == "opener" and set(res["scores"]) == set(c.keys) == set(learned)
    for key in c.keys:
        sc = res["scores"][key]
        assert sc["points"] == c.sides[key].score(P) and sc["utility"] >= 0
        assert sc["node"] == st[key].node_id and learned[key]["reward"] == sc["reward"]
    for i, key in enumerate(c.keys):                       # each sees only its own secret
        assert c.sides[key].secret in chat.users[i]
        assert all(c.sides[o].secret not in chat.users[i] for o in c.keys if o != key)
    assert "Still needed: you, the " + c.sides["third"].role in chat.users[1]
    assert "(offers: " in chat.users[1] and "accepts the offer on the table" in chat.users[2]
    ok("15c the speaker rotates C -> B -> A, each with its own full pipeline (own read, emotion, notes, "
       "secret); a deal when both other sides accept the offer on the table; each side scored and "
       "learning from its own R")

    # a new offer clears acceptances; re-offering the table package counts as accepting it
    st = seats()
    chat = ScriptChat([offer(P), "ACCEPT", "No, this.\n" + offer(Q), "ACCEPT", offer(Q)])
    res = play_ring_match(c, st, chat, "ring-counter")
    assert res["agreement"] and res["package"] == Q and res["turns"] == 5 and res["proposed_by"] == "third"
    assert res["transcript"][4]["supports"] and res["offers"] == 2
    assert res["transcript"][2]["table"]["accepted"] == []
    # accepting with no offer, or one's own offer, changes nothing
    st = seats()
    chat = ScriptChat(["ACCEPT", offer(P), "ACCEPT", "Talk.\nOFFER: none", "ACCEPT"] + ["OFFER: none"] * 10)
    res = play_ring_match(c, st, chat, "ring-own", max_turns=6)
    mv = [t["move"] for t in res["transcript"]]
    # C accepts nothing; B offers; A accepts; C passes; B "accepts" its own offer
    assert mv[:5] == ["accept_without_offer", "offer", "accept", "none", "accept_without_offer"], mv
    assert res["transcript"][4]["table"]["accepted"] == ["third"] and not res["agreement"]
    ok("15d a new offer replaces the table and clears acceptances; re-offering it counts as accepting; "
       "accepting nothing or one's own offer changes nothing")

    # no side may accept (or re-offer) a package below its own floor
    low = next(p for p in c.packages() if c.sides["responder"].score(p) < c.sides["responder"].reservation)
    for b_line in ("Fine.\nACCEPT", offer(low)):
        st = seats()
        chat = ScriptChat([offer(low), b_line, "ACCEPT"] + ["OFFER: none"] * 10)
        res = play_ring_match(c, st, chat, "ring-floor", max_turns=3)
        t1 = res["transcript"][1]
        assert t1["move"] == "accept_below_floor" and t1["package"] == low, t1["move"]
        assert "responder" not in res["transcript"][2]["table"]["accepted"] and not res["agreement"]
    ok("15d2 a side cannot accept, or back by re-offering, a package below its own floor")

    # WALK by any side ends it for all three; the clock ends with no deal; R = 0
    st = seats()
    res = play_ring_match(c, st, ScriptChat([offer(P), "No.\nWALK"]), "ring-walk")
    assert not res["agreement"] and res["walked_by"] == "responder" and res["turns"] == 2
    assert all(s["reward"] == 0 for s in res["scores"].values()) and len(res["scores"]) == 3
    assert ring_turn_limit(c, 8) == 9 and ring_turn_limit(c, 9) == 9 and ring_turn_limit(c) == c.turns
    st = seats()
    res = play_ring_match(c, st, ScriptChat(["OFFER: none"] * 9), "ring-clock", max_turns=8)
    assert res["turns"] == 9 and not res["agreement"] and all(s["reward"] == 0 for s in res["scores"].values())
    assert [t["node"] for t in res["transcript"]] == list(schedule.RING) * 3
    ok("15e WALK by any side ends it for all three; --max-turns 8 becomes 9 (equal turns); "
       "no deal scores 0 for every side")

    # the runner: one file per round, the first speaker's ring queue, memory carried across rounds
    out, draws = tempfile.mkdtemp(prefix="ringout_"), tempfile.mkdtemp(prefix="ringdraws_")
    mock = Mock()
    try:
        cast = read_slots(root)
        chat = StatelessChat(mock.url, "m", kind="llamacpp")
        saved = {}
        for n in schedule.RING:
            p = os.path.join(Character.for_slot(n, root, cast[n]).mem_bank, "emotion_model.json")
            saved[n] = os.path.getmtime(p) if os.path.exists(p) else None
        r = rcm.run_ring_schedule(root, cast, schedule.RING, 2, cards, chat, emb, theta, 1, False,
                                  out, "20990101_000010", draws_dir=draws, max_turns=3, quiet=True)
        assert len(r) == 2 and [x["round"] for x in r] == [1, 2] and all(x["mode"] == "ring" for x in r)
        assert [x["card"] for x in r] == [q3[0].id, q3[1].id]
        assert all(x["ring"] == list(schedule.RING) for x in r)
        assert len([f for f in os.listdir(out) if f.endswith(".json")]) == 2
        with open(os.path.join(out, r[0]["match"] + ".json"), encoding="utf-8") as fh:
            res = json.load(fh)
        assert [t["node"] for t in res["transcript"]] == list(schedule.RING)
        with open(os.path.join(out, r[0]["match"] + ".md"), encoding="utf-8") as fh:
            md = fh.read()
        assert all(cast[n] in md for n in schedule.RING)
        for n in schedule.RING:          # every character's learned state saved, in its own folder
            p = os.path.join(Character.for_slot(n, root, cast[n]).mem_bank, "emotion_model.json")
            assert os.path.exists(p) and os.path.getmtime(p) != saved[n]
        assert cl.next_draw(draws, "node_c", 3) == 2 and cl.next_draw(draws, "node_c") == 0
        r2 = rcm.run_ring_schedule(root, cast, schedule.RING, 1, cards, chat, emb, theta, 1, False,
                                   out, "20990101_000011", draws_dir=draws, max_turns=3, quiet=True)
        assert r2[0]["card"] == q3[2].id
    finally:
        mock.close()
        for d in (out, draws):
            shutil.rmtree(d, ignore_errors=True)
    ok("15f the runner plays one three-way negotiation per round from node_c's three-sided queue (the "
       "next run draws the next card), writes one trace per round and saves all three characters' state")

    # HOAH supplies three-sided situations (parties=3); a two-sided answer falls back
    from hoah.client import InProcessHoahClient
    from hoah.source import HoahSituationSource
    draws = tempfile.mkdtemp(prefix="ringhoah_")
    try:
        src = HoahSituationSource(InProcessHoahClient(), cards, cl.read_queues(), draws,
                                  skill_cards=True, mix=1.0, log=lambda *a: None)
        card, info = src.next("node_c", "calm", parties=3)
        assert info["via"] == "hoah" and card.parties == 3 and card.id == q3[0].id and not info["kind"]
        assert card.sides["third"].role in info["speech"]["text"]

        class TwoSided:
            id = "two-sided"

            def call(self, args):
                return InProcessHoahClient().call({k: v for k, v in args.items() if k != "parties"})
        card, info = HoahSituationSource(TwoSided(), cards, cl.read_queues(), draws,
                                         log=lambda *a: None).next("node_c", "calm", parties=3)
        assert info["via"] == "library-fallback" and card.parties == 3 and "3-sided" in info["fallback_reason"]
    finally:
        shutil.rmtree(draws, ignore_errors=True)
    ok("15g HOAH serves three-sided situations for ring rounds (parties=3); a two-sided answer falls "
       "back to the first speaker's next three-sided library card")

    # the whole ring through the MCP API (run_character_loop default)
    from hoah.loop import LoopRunner
    from hoah.server import HoahServer, LibraryBackend
    tmp = tempfile.mkdtemp(prefix="ringloop_")
    saved = (rcm.ROOT, rcm.DRAWS, rcm.OUT, os.environ.get("SIDECAR_FEED"), os.environ.get("SIDECAR_CHARLOG_DIR"))
    mock = Mock()
    try:
        rcm.ROOT, rcm.DRAWS, rcm.OUT = root, os.path.join(tmp, "draws"), os.path.join(tmp, "out")
        os.environ["SIDECAR_FEED"] = os.path.join(tmp, "feed.jsonl")
        os.environ["SIDECAR_CHARLOG_DIR"] = os.path.join(tmp, "charlog")
        chat = StatelessChat(mock.url, "m", kind="llamacpp")
        srv = HoahServer(LibraryBackend())
        srv.loop = LoopRunner(client_factory=lambda: InProcessHoahClient(srv), log=lambda s: None,
                              run_fn=lambda argv, **kw: rcm.run(argv, chat=chat, embedder=emb, **kw))
        st = srv.call_tool("run_character_loop", {"max_turns": 3, "k": 1, "wait": True})
        assert st["status"] == "done", st
        assert st["matches"] == 1 and st["summary"][0]["situation_via"] == "hoah", st["summary"]
        with open(os.path.join(rcm.OUT, st["summary"][0]["match"] + ".json"), encoding="utf-8") as fh:
            res = json.load(fh)
        assert res["mode"] == "ring" and [t["node"] for t in res["transcript"]] == list(schedule.RING)
        with open(os.environ["SIDECAR_FEED"], encoding="utf-8") as fh:
            ev = [json.loads(line) for line in fh]
        start = [e for e in ev if e["kind"] == "match_start"][0]
        assert start["mode"] == "ring" and [x["node"] for x in start["ring"]] == list(schedule.RING)
    finally:
        mock.close()
        rcm.ROOT, rcm.DRAWS, rcm.OUT = saved[:3]
        for k, v in (("SIDECAR_FEED", saved[3]), ("SIDECAR_CHARLOG_DIR", saved[4])):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(tmp, ignore_errors=True)
    ok("15h run_character_loop's default is the ring: one three-way negotiation on a HOAH situation, "
       "C -> B -> A, announced as one ring in the live feed")


def yaml_load(path):
    import yaml
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def schedule_pairs():
    from character import schedule
    return schedule.PAIRINGS


def test_unique_match_files():
    """A 2-lap schedule (each pair repeats in lap 2) gives 6 distinct files and 6 rows."""
    sys.path.insert(0, os.path.join(_ROOT, "scripts"))
    import run_character_match as rcm
    import run_experiment as rx
    from character import schedule
    from character.character import read_slots
    root, out, res_dir = _tmp_root(), tempfile.mkdtemp(prefix="charout_"), tempfile.mkdtemp(prefix="charres_")
    mock = Mock()
    saved = (rx.MATCH_OUT, rx.RESULTS)
    try:
        cast = read_slots(root)
        summary = rcm.run_schedule(root, cast, schedule.PAIRINGS, 2, False, [_scenario()],
                                   StatelessChat(mock.url, "m", kind="llamacpp"), FallbackEmbedder(),
                                   _synthetic_theta(), 1, True, 2, out, "20990101_000000", quiet=True)
        js = sorted(f for f in os.listdir(out) if f.endswith(".json"))
        mds = [f for f in os.listdir(out) if f.endswith(".md")]
        assert len(summary) == 6 and len({s["match"] for s in summary}) == 6, summary
        assert len(js) == 6 and len(mds) == 6, js
        assert [s["lap"] for s in summary] == [1, 1, 1, 2, 2, 2] and [s["match_index"] for s in summary] == list(range(1, 7))
        assert "_m01_lap1_node_c-" in js[0] and "_m06_lap2_node_a-" in js[5], js
        try:
            rcm.write_new(os.path.join(out, js[0]), "x")
            raise AssertionError("an existing result file was overwritten")
        except FileExistsError:
            pass
        rx.MATCH_OUT, rx.RESULTS = out, res_dir
        cfg = {"slots": {s[-1]: cast[s] for s in cast}, "match": {"k": 1, "rounds": 2}, "run": {"seed": 0}}
        rows = rx.collect(cfg, "test", "cbacba", os.path.join(res_dir, "run"), js)
        assert len(rows) == 6 and len({r["match_id"] for r in rows}) == 6
        assert [r["round"] for r in rows] == [1, 1, 1, 2, 2, 2]
        lines = open(os.path.join(res_dir, "results.jsonl"), encoding="utf-8").read().splitlines()
        assert len(lines) == 6 and len(os.listdir(os.path.join(res_dir, "run", "matches"))) == 12
        try:
            rx.collect(cfg, "test", "cbacba", os.path.join(res_dir, "run"), js[:1])
            raise AssertionError("collect overwrote a copied result")
        except rx.RunError:
            pass
    finally:
        rx.MATCH_OUT, rx.RESULTS = saved
        mock.close()
        for d in (root, out, res_dir):
            shutil.rmtree(d, ignore_errors=True)
    ok("11 a 2-lap schedule writes 6 distinct match files (+6 traces) and 6 summary rows; "
       "ids carry match index and lap; existing files are never overwritten")


# ---------------------------------------------------------------- 12
def test_inbox_and_feed():
    """Operator messages reach only the addressed character, for its next match
    only; every turn and result goes to the live feed."""
    sys.path.insert(0, os.path.join(_ROOT, "scripts"))
    import run_character_match as rcm
    from character import inbox, schedule
    from character.character import read_slots
    from character.feed import Feed
    root, out = _tmp_root(), tempfile.mkdtemp(prefix="charout_")
    feed_file = os.path.join(out, "feed.jsonl")
    mock = Mock()
    try:
        cast = read_slots(root)
        target = inbox.resolve_mem_bank(root, cast["node_b"], cast)
        assert [t["slot"] for t in target] == ["node_b"]
        assert [t["slot"] for t in inbox.resolve_mem_bank(root, "c", cast)] == ["node_c"]
        assert len(inbox.resolve_mem_bank(root, "all", cast)) == 3
        for bad in ("", " " * 3, "x" * (inbox.MAX_MESSAGE_CHARS + 1)):
            try:
                inbox.post(target[0]["mem_bank"], bad)
                raise AssertionError(f"bad message accepted: {bad[:10]!r}")
            except inbox.InboxError:
                pass
        try:
            inbox.resolve_mem_bank(root, "nobody", cast)
            raise AssertionError("unknown target accepted")
        except inbox.InboxError:
            pass
        msg = inbox.post(target[0]["mem_bank"], "Hold at 45 days this time.", "operator")
        assert [m.id for m in inbox.unread(target[0]["mem_bank"])] == [msg.id]

        feed = Feed("20990101_000001", feed_file)
        feed.emit("run_start", source="test", cast=cast)
        summary = rcm.run_schedule(root, cast, schedule.PAIRINGS, 1, False, [_scenario()],
                                   StatelessChat(mock.url, "m", kind="llamacpp"), FallbackEmbedder(),
                                   _synthetic_theta(), 1, True, 2, out, "20990101_000001",
                                   quiet=True, feed=feed)
        assert inbox.latest_cast(feed_file) == cast
        # delivered once, in node_b's first match (c-b), with a reply recorded
        assert inbox.unread(target[0]["mem_bank"]) == []
        hist = inbox.history(target[0]["mem_bank"])
        assert hist[0]["delivery"]["cycle"] == summary[0]["match"] and hist[0]["delivery"]["reply"]
        chats = [b for _, p, b in mock.model_calls() if p == "/v1/chat/completions"
                 and b["max_tokens"] > 4]
        with_msg = [b for b in chats if "Hold at 45 days" in b["messages"][0]["content"]]
        assert with_msg, "the message never reached a system message"
        # only node_b's calls carry it, and not in its second match (b-a)
        names = {s: Character.for_slot(s, root, cast[s]).spec["display_name"] for s in cast}
        for b in with_msg:
            assert names["node_b"] in b["messages"][0]["content"], "message leaked to another character"
        second = [b for b in chats if names["node_b"] in b["messages"][0]["content"]
                  and "Between cycles" not in b["messages"][1]["content"]][-1]
        assert "Hold at 45 days" not in second["messages"][0]["content"], "message outlived its cycle"
        # the feed: start, every turn, end, message + reply
        events = [json.loads(l) for l in open(feed_file, encoding="utf-8")]
        kinds = [e["kind"] for e in events]
        assert kinds.count("match_start") == 3 and kinds.count("match_end") == 3
        assert kinds.count("turn") == sum(r["turns"] for r in summary)
        assert kinds.count("message") == 1 and kinds.count("reply") == 1
        turn = next(e for e in events if e["kind"] == "turn")
        for key in ("character", "emotion", "text", "thought", "move", "node"):
            assert key in turn, key
        # listen.py renders every event kind without error
        import listen
        style = listen.Style(color=False)
        lines = [listen.format_event(e, style, thoughts=True) for e in events]
        assert all(lines), [e["kind"] for e, l in zip(events, lines) if not l]
        assert "(private)" in "\n".join(l for l in lines if l)
        only_b = [e for e in events if listen.matches_who(e, cast["node_b"])]
        assert all(e.get("character") in (None, cast["node_b"]) for e in only_b if e["kind"] == "turn")
    finally:
        mock.close()
        for d in (root, out):
            shutil.rmtree(d, ignore_errors=True)
    ok("12 an operator message reaches only its character, in its next match only, with one "
       "reply; the live feed carries every turn, result, message and reply; listen.py renders them")


def test_state_persists_across_rounds(root):
    """Everything a character learns survives save -> new process -> load: the
    calibrated scorer and its CPU student (teacher buffer included), Q-tables of
    both gap bucketings, and calibration state while that switch is off."""
    from models import coherence_distiller as cd
    from models import q_state
    from models.bayesian_multiagent import BayesianTransitionModel as Model
    ch = Character.for_node("node_a", root)
    p = os.path.join(ch.mem_bank, "emotion_model.json")
    if os.path.exists(p):
        os.remove(p)
    two, four = q_state.LearningConfig(), q_state.LearningConfig(gap_tiers=4)

    m = Model(learning=two, calibrated_scoring=True)
    k2 = q_state.state_key("N", "A", "early", True)
    m.online_rl_agent.table.q[k2] = np.arange(7, dtype=float)
    names = list(m.scorer.weights)
    m.scorer.weights = {n: float(i + 1) for i, n in enumerate(names)}
    m.scorer._normalize()
    rng = np.random.default_rng(1)
    for _ in range(10):        # fewer than min_samples: only a persisted buffer can ever warm it
        m.scorer.student.record_teacher(rng.random(cd.FEATURE_DIM), rng.random((7, 3)) + 0.1)
    want_w = dict(m.scorer.weights)
    ch.save_emotion_model(m)

    m2 = Model(learning=two, calibrated_scoring=True)
    assert ch.load_emotion_model(m2)
    assert all(abs(m2.scorer.weights[n] - want_w[n]) < 1e-9 for n in names), m2.scorer.weights
    assert len(m2.scorer.student.teacher_x) == 10 and len(m2.scorer.student.teacher_y) == 10
    assert np.allclose(m2.online_rl_agent.table.q[k2], np.arange(7))
    for _ in range(6):         # the resumed buffer reaches min_samples and the student warms up
        m2.scorer.student.record_teacher(rng.random(cd.FEATURE_DIM), rng.random((7, 3)) + 0.1)
    assert m2.scorer.student.is_warm
    ch.save_emotion_model(m2)
    ok("14a calibrated scorer weights and the CPU student (teacher buffer, Adam) resume across matches")

    off = Model(learning=two, calibrated_scoring=False)
    assert ch.load_emotion_model(off)
    ch.save_emotion_model(off)                      # a run with the switch off ...
    on = Model(learning=two, calibrated_scoring=True)
    ch.load_emotion_model(on)                       # ... keeps calibration for the next run with it on
    assert on.scorer.student.is_warm and len(on.scorer.student.teacher_x) == 16
    assert all(abs(on.scorer.weights[n] - want_w[n]) < 1e-9 for n in names)
    ok("14b a run with calibrated scoring off carries its saved state unchanged")

    m4 = Model(learning=four)
    ch.load_emotion_model(m4)
    assert k2 not in m4.online_rl_agent.table.q, "2-tier keys leaked into the 4-tier table"
    k4 = q_state.state_key("N", "A", "early", True, "near_win")
    m4.online_rl_agent.table.q[k4] = np.ones(7)
    ch.save_emotion_model(m4)
    back2 = Model(learning=two)
    ch.load_emotion_model(back2)
    assert np.allclose(back2.online_rl_agent.table.q[k2], np.arange(7)), "2-tier Q lost on a tier switch"
    assert k4 not in back2.online_rl_agent.table.q
    ch.save_emotion_model(back2)
    back4 = Model(learning=four)
    ch.load_emotion_model(back4)
    assert np.allclose(back4.online_rl_agent.table.q[k4], np.ones(7)), "4-tier Q lost on a tier switch"
    ok("14c switching gap tiers parks the other Q-table and resumes it when switched back")

    base = yaml_load(os.path.join(_ROOT, "experiments", "presets", "base.yaml"))
    assert base["run"]["reset_at_start"] is False, "base preset archives character state at run start"
    ok("14d the base preset keeps character state across runs (reset_at_start: false)")


def test_reflection_memory(theta):
    """Private reflection -> the character's own LightMem (Addi, 2026-12-07):
    each turn's private read and each match's outcome are stored per slot AND
    character, recalled into later matches' private line, owner-stamped,
    decaying in turns, and switchable off."""
    from character import reflection
    from character import cards as cl
    from character import schedule
    from character.ring_match import play_ring_match
    from memory.lightmem import MemoryOwnershipError
    from models.bayesian_multiagent import BayesianTransitionModel

    root = _tmp_root()
    try:
        emb = FallbackEmbedder()
        c = cl.slot_queue("node_c", cl.load_all(), parties=3)[0]
        P = c.zone()[0]

        def seats(on=True):
            out = {}
            for key, n in zip(c.keys, schedule.RING):
                ch = Character.for_slot(n, root)
                out[key] = Side(ch, BayesianTransitionModel(), Retriever.load(ch, emb), theta=theta,
                                k=1, reflections=reflection.open_for(ch, emb, on))
            return out

        # match 1: B puts a zone package down, nobody takes it, the clock runs out
        st = seats()
        replies = ["Let me hear you first.\nOFFER: none", "Here.\nOFFER: " + c.describe(P)] + \
                  ["Hm.\nOFFER: none"] * 4
        res = play_ring_match(c, st, ScriptChat(replies), "refl-1", max_turns=6)
        assert not res["agreement"] and res["turns"] == 6
        assert all(t["recalled"] == [] for t in res["transcript"]), "nothing to recall in a first match"
        for key, side in st.items():
            r = side.reflections
            assert len(r) == 3 and r.turns == 2, (key, len(r), r.turns)     # 2 turns + 1 match
            with open(r.store_path, encoding="utf-8") as fh:
                assert json.load(fh)["owner"] == side.character.owner()
            assert os.path.dirname(r.dir) == side.character.mem_bank
            rows = [json.loads(x) for x in open(r.log_path, encoding="utf-8")]
            assert [x["kind"] for x in rows] == ["turn", "turn", "match"]
        opener_match = [json.loads(x) for x in open(st["opener"].reflections.log_path, encoding="utf-8")][-1]
        assert "Best offer I was shown" in opener_match["text"] and "Lesson:" in opener_match["text"]
        ok("16a each side's private turn reads and its match reflection land in its OWN LightMem "
           "(mem_banks/<slot>/<character>/reflection/, owner-stamped), clock = its own turns")

        # match 2, fresh Sides (a new run): earlier reflections are recalled into the private line
        st2 = seats()
        chat = ScriptChat(["Hm.\nOFFER: none"] * 3)
        res2 = play_ring_match(c, st2, chat, "refl-2", max_turns=3)
        first = res2["transcript"][0]
        assert first["recalled"] and all(h["match"] == "refl-1" for h in first["recalled"]), first["recalled"]
        assert "From your own past" in chat.users[0] and "From your own past" in first["evaluation"]
        assert all(h["match"] != "refl-2" for t in res2["transcript"] for h in t["recalled"])
        ok("16b in a later match each side recalls its own earlier reflections (never the current "
           "match's) into its private evaluation line; recalled ids are on the turn record")

        # isolation: another slot's store is refused; decay runs on the character's own turns
        a = Character.for_slot("node_a", root)
        b = Character.for_slot("node_b", root)
        rb = reflection.open_for(b, emb, True)
        os.makedirs(os.path.join(a.mem_bank, "reflection"), exist_ok=True)
        for f in ("lightmem.json", "clock.json"):
            shutil.copy(os.path.join(rb.dir, f), os.path.join(a.mem_bank, "reflection", f))
        try:
            reflection.open_for(a, emb, True)
            raise AssertionError("node_a opened node_b's reflections")
        except (MemoryOwnershipError, OwnershipError):
            pass
        e = rb.mem.entries()[0]
        s0 = rb.mem.strength_of(e)
        rb.turns += int(reflection.HALF_LIFE_TURNS)
        assert abs(rb.mem.strength_of(e) - s0 / 2) < 1e-6
        ok("16c another slot's reflection store is refused; reflections fade by half every "
           f"{reflection.HALF_LIFE_TURNS:g} of the character's own turns")

        # off switch: no recall, no files
        shutil.rmtree(os.path.join(a.mem_bank, "reflection"))
        st3 = seats(on=False)
        assert all(s.reflections is None for s in st3.values())
        chat = ScriptChat(["Hm.\nOFFER: none"] * 3)
        res3 = play_ring_match(c, st3, chat, "refl-3", max_turns=3)
        assert all("From your own past" not in u for u in chat.users)
        assert all(t["recalled"] == [] for t in res3["transcript"])
        assert not os.path.exists(os.path.join(a.mem_bank, "reflection"))
        saved = os.environ.get(reflection.ENV)
        os.environ[reflection.ENV] = "0"
        try:
            assert reflection.open_for(a, emb) is None
        finally:
            if saved is None:
                os.environ.pop(reflection.ENV, None)
            else:
                os.environ[reflection.ENV] = saved
        ok("16d --no-reflection-memory / EMOMAS_REFLECTION_MEMORY=0: no recall and nothing written")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    root = _tmp_root()
    try:
        theta_synth = _synthetic_theta()
        test_index_independence(root)
        test_match_llamacpp(root, theta_synth)
        test_cache_failures_are_loud()
        test_vllm_untouched()
        test_negotiators_pass_history()
        test_estimator_separates(theta_synth)
        test_orchestrator_reward()
        test_template_validation()
        test_swap_round_trip(root, theta_synth)
        test_structured_moves(root, theta_synth)
        test_perception(root, theta_synth)
        test_schedule()
        test_unique_match_files()
        test_inbox_and_feed()
        test_cards(root, theta_synth)
        test_state_persists_across_rounds(root)
        test_ring(root, theta_synth)
        test_reflection_memory(theta_synth)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\nALL {len(PASSED)} CHARACTER CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
