"""
Stage 1 character matches on the host (proposals/character_dialogue/DESIGN.md).

Ring mode (the default, Addi 2026-12-07): a round is ONE situation with three
sides, and the speaker rotates C -> B -> A -> C every turn, each speaker running
the full turn pipeline (character/ring_match.py). The round's situation is
three-sided, from HOAH (parties=3) or the first speaker's three-sided library
cards. --mode pairwise keeps the old loop below: three two-party matches a
round (C-B, B-A, A-C).

Two characters negotiate a situation turn by turn. v2 default (Addi,
2026-12-07): each match asks the HOAH MCP tool (emomas/hoah/) for its situation,
giving the opener's emotional query and asking for speech; the card library is
HOAH's fallback (--source cards plays the library directly, --source debt the
old debt CSV path); each has its own prompt,
RAG index, emotion model and manipulation read, all saved under
mem_banks/<slot>/<character_id>/. Which character sits in which slot comes from
slots.yaml (or --slot_a/--slot_b/--slot_c for this run only); which slots meet
comes from emomas/character/schedule.py.

  # servers: chat on :8080, embeddings on :8081 (llama-server, see DESIGN.md)
  $env:LLM_SERVER='llamacpp'; $env:VLLM_ENDPOINT='http://127.0.0.1:8080/v1'
  $env:VLLM_MODEL='qwen2.5-7b-instruct'; $env:EMBED_ENDPOINT='http://127.0.0.1:8081/v1'
  python scripts/run_character_match.py                      # default: one round = one three-way negotiation, C->B->A->C, from HOAH
  python scripts/run_character_match.py --mode pairwise      # the old round: three matches C->B, B->A, A->C
  python scripts/run_character_match.py --ring c,a,b         # one-off: another speaking order (first opens)
  python scripts/run_character_match.py --hoah-cmd "python scripts/hoah_server.py"   # HOAH as a separate MCP server
  python scripts/run_character_match.py --skill-cards        # also play Bayesian skill cards grown from HOAH's skills
  python scripts/run_character_match.py --rounds 3           # three rounds, a fresh card each match
  python scripts/run_character_match.py --mode pairwise --pairs c-b --card treaty_02 --slot_b example_experimental
  python scripts/run_character_match.py --source debt --rounds 2   # the old debt benchmark path
  python scripts/run_character_match.py --build-only          # (re)build the 3 indexes

Writes one JSON per match to emomas/results/character_matches/.
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMOMAS = os.path.join(ROOT, "emomas")
sys.path[:0] = [EMOMAS, ROOT]

from character import cards as cardlib  # noqa: E402
from character import schedule  # noqa: E402
from character.card_match import play_card_match  # noqa: E402
from character.card_match import trace_markdown as card_trace  # noqa: E402
from character.character import SLOTS, Character, read_slots  # noqa: E402
from character.embedder import make_embedder  # noqa: E402
from character.feed import Feed, NullFeed  # noqa: E402
from character.inbox import deliver  # noqa: E402
from character.llm import StatelessChat  # noqa: E402
from character.manipulation import load_theta  # noqa: E402
from character.match import Side, play_match, trace_markdown  # noqa: E402
from character.ring_match import play_ring_match  # noqa: E402
from character import reflection  # noqa: E402
from character.retriever import Retriever  # noqa: E402
from hoah.charlog import LoggingFeed  # noqa: E402
from hoah.client import make_client  # noqa: E402
from hoah.source import HoahSituationSource, emotional_query  # noqa: E402

OUT = os.path.join(EMOMAS, "results", "character_matches")
DRAWS = os.path.join(ROOT, "mem_banks")       # mem_banks/<slot>/card_draws.json


def match_id(stamp: str, idx: int, lap: int, cred: str, debt: str, cast: dict, scenario_id: str) -> str:
    """Unique per match in a run: the play index and lap keep a pair that repeats
    in a later lap from reusing (and overwriting) an earlier match's id."""
    return f"{stamp}_m{idx:02d}_lap{lap}_{cred}-{cast[cred]}_vs_{debt}-{cast[debt]}_{scenario_id}"


def write_new(path: str, text: str) -> None:
    """Write a result file; refuse to overwrite one that already exists."""
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(text)


def run_schedule(root: str, cast: dict, pairings, laps: int, swap: bool, scenarios, chat, embedder,
                 theta, k: int, rebuild: bool, max_turns: int, out_dir: str, stamp: str,
                 on_turn=None, quiet: bool = False, feed: Feed = None, calibrated=None, reflect=None) -> list:
    """Play every match of the schedule; one JSON + one MD per match in out_dir.
    Returns one summary row per match, in play order.

    Before each match, both characters receive any unread operator messages
    (character/inbox.py); every turn and result also goes to ``feed`` (the live
    feed that scripts/listen.py follows)."""
    feed = feed or NullFeed(stamp)
    sides, summary = {}, []
    os.makedirs(out_dir, exist_ok=True)
    say = (lambda *a, **kw: None) if quiet else print
    idx = 0
    for lap, cred, debt in schedule.matches(pairings, laps, swap_roles=swap):
        for node in (cred, debt):
            if node not in sides:
                sides[node] = make_side(node, cast[node], embedder, theta, k, rebuild, root, say,
                                        calibrated=calibrated, reflect=reflect)
        for sc in scenarios:
            idx += 1
            mid = match_id(stamp, idx, lap, cred, debt, cast, sc["id"])
            say(f"\n=== {mid}: {cred} ({cast[cred]}) creditor vs {debt} ({cast[debt]}) debtor ===", flush=True)
            for node in (cred, debt):
                sides[node].operator_messages = deliver(sides[node].character, chat, mid, feed)
                if sides[node].operator_messages:
                    say(f"  [{node}] {len(sides[node].operator_messages)} operator message(s) delivered")
            feed.emit("match_start", match=mid, lap=lap, scenario=sc["id"],
                      creditor={"node": cred, "character": cast[cred]},
                      debtor={"node": debt, "character": cast[debt]})

            def turn_hook(entry, _mid=mid):
                feed.turn(_mid, entry)
                if on_turn:
                    on_turn(entry)

            try:
                res = play_match(sc, sides[cred], sides[debt], chat, mid, max_turns=max_turns,
                                 on_turn=turn_hook)
            finally:
                for node in (cred, debt):
                    sides[node].operator_messages = []
            feed.emit("match_end", match=mid, agreement=res["agreement"], agreed=res["agreed"],
                      turns=res["turns"],
                      scores={role: {"character": s["character"], "utility": s["utility"],
                                     "reward": s["reward"], "m": s["manipulation"]["m"]}
                              for role, s in res["scores"].items()})
            res["embedder"] = embedder.id
            res["match_index"], res["lap"] = idx, lap
            write_new(os.path.join(out_dir, f"{mid}.json"), json.dumps(res, indent=1, ensure_ascii=False))
            write_new(os.path.join(out_dir, f"{mid}.md"), trace_markdown(res))
            for role, s in res["scores"].items():
                say(f"  {role:8} {s['node']} ({s['character']}): m={s['manipulation']['m']} "
                    f"utility={s['utility']} reward={s['reward']}")
            say(f"  moves: {res['moves']}  agreement={res['agreement']} agreed={res['agreed']}")
            summary.append({"match": mid, "match_index": idx, "lap": lap, "cast": res["cast"],
                            "moves": res["moves"], "agreement": res["agreement"], "agreed": res["agreed"],
                            "turns": res["turns"], "scores": res["scores"]})
    return summary


def card_match_id(stamp: str, idx: int, rnd: int, op: str, rs: str, cast: dict, card_id: str) -> str:
    return f"{stamp}_m{idx:02d}_r{rnd}_{op}-{cast[op]}_vs_{rs}-{cast[rs]}_{card_id}"


def run_card_schedule(root: str, cast: dict, pairings, rounds: int, swap: bool, cards: dict, chat,
                      embedder, theta, k: int, rebuild: bool, out_dir: str, stamp: str,
                      draws_dir: str = DRAWS, force_card: str = "", max_turns=None,
                      on_turn=None, quiet: bool = False, feed: Feed = None,
                      hoah: HoahSituationSource = None, hoah_query: str = "", calibrated=None, reflect=None) -> list:
    """Situation-card matches. Each match draws the next situation for the
    OPENER's own queue and records the draw, so every match of every round, in
    this run and the next, meets a new situation: from HOAH when `hoah` is given
    (the opener's emotional query in, speech out; library fallback), otherwise
    straight from the card library (cards/queues.yaml). One JSON + one MD per
    match in out_dir; returns one summary row per match."""
    feed = feed or NullFeed(stamp)
    sides, summary = {}, []
    os.makedirs(out_dir, exist_ok=True)
    say = (lambda *a, **kw: None) if quiet else print
    queues = cardlib.read_queues(os.path.join(root, "emomas", "data", "cards", "queues.yaml")) \
        if os.path.exists(os.path.join(root, "emomas", "data", "cards", "queues.yaml")) else cardlib.read_queues()
    for idx, (rnd, op, rs) in enumerate(schedule.matches(pairings, rounds, swap_roles=swap), 1):
        for node in (op, rs):
            if node not in sides:
                sides[node] = make_side(node, cast[node], embedder, theta, k, rebuild, root, say,
                                        calibrated=calibrated, reflect=reflect)
        hinfo = None
        if force_card:
            card = cards[force_card]
        elif hoah is not None:
            query = hoah_query or emotional_query(sides[op].character.spec)
            card, hinfo = hoah.next(op, query)
            feed.emit("hoah", node=op, character=cast[op], query=query, via=hinfo["via"],
                      card=card.id, skill_kind=hinfo.get("kind"), skills=hinfo.get("skills"),
                      text=(hinfo.get("speech") or {}).get("text", ""),
                      emotion=(hinfo.get("speech") or {}).get("emotion"))
            if hinfo.get("kind"):
                say(f"  [hoah] {op}: skill card {card.id} (kind {hinfo['kind']}, built on {hinfo['base_card']})")
        else:
            card = cardlib.pick_card(cardlib.slot_queue(op, cards, queues), cardlib.next_draw(draws_dir, op))
            cardlib.record_draw(draws_dir, op, card.id)
        mid = card_match_id(stamp, idx, rnd, op, rs, cast, card.id)
        say(f"\n=== {mid}: {op} ({cast[op]}) as {card.sides['opener'].role} vs "
            f"{rs} ({cast[rs]}) as {card.sides['responder'].role} | {card.title} ===", flush=True)
        for node in (op, rs):
            sides[node].operator_messages = deliver(sides[node].character, chat, mid, feed)
            if sides[node].operator_messages:
                say(f"  [{node}] {len(sides[node].operator_messages)} operator message(s) delivered")
        feed.emit("match_start", match=mid, round=rnd, scenario=card.id, card=card.id,
                  family=card.family, tier=card.tier,
                  opener={"node": op, "character": cast[op], "role": card.sides["opener"].role},
                  responder={"node": rs, "character": cast[rs], "role": card.sides["responder"].role})

        def turn_hook(entry, _mid=mid):
            feed.turn(_mid, entry)
            if on_turn:
                on_turn(entry)

        try:
            res = play_card_match(card, sides[op], sides[rs], chat, mid, on_turn=turn_hook,
                                  max_turns=max_turns)
        finally:
            for node in (op, rs):
                sides[node].operator_messages = []
        feed.emit("match_end", match=mid, agreement=res["agreement"], agreed=res["agreed"],
                  walked_by=res["walked_by"], turns=res["turns"],
                  scores={key: {"character": s["character"], "points": s["points"], "utility": s["utility"],
                                "reward": s["reward"], "m": s["manipulation"]["m"]}
                          for key, s in res["scores"].items()})
        res["embedder"] = embedder.id
        res["match_index"], res["round"] = idx, rnd
        if hinfo is not None:
            post = hoah.observe(hinfo, res)
            res["hoah"] = {**hinfo, **({"posterior": {"alpha": post[0], "beta": post[1]}} if post else {})}
        write_new(os.path.join(out_dir, f"{mid}.json"), json.dumps(res, indent=1, ensure_ascii=False))
        write_new(os.path.join(out_dir, f"{mid}.md"), card_trace(res))
        for key, s in res["scores"].items():
            say(f"  {key:9} {s['node']} ({s['character']}): points={s['points']} m={s['manipulation']['m']} "
                f"utility={s['utility']} reward={s['reward']}")
        say(f"  moves: {res['moves']}  agreement={res['agreement']} agreed={res['agreed']}")
        summary.append({"match": mid, "match_index": idx, "round": rnd, "card": card.id,
                        "situation_via": hinfo["via"] if hinfo else ("forced" if force_card else "library"),
                        "skill_kind": hinfo.get("kind") if hinfo else None,
                        "family": card.family, "tier": card.tier, "cast": res["cast"],
                        "moves": res["moves"], "agreement": res["agreement"], "agreed": res["agreed"],
                        "walked_by": res["walked_by"], "turns": res["turns"], "scores": res["scores"]})
    return summary


def ring_match_id(stamp: str, idx: int, rnd: int, order, cast: dict, card_id: str) -> str:
    return f"{stamp}_m{idx:02d}_r{rnd}_ring_" + "_".join(f"{n[-1]}-{cast[n]}" for n in order) + f"_{card_id}"


def run_ring_schedule(root: str, cast: dict, order, rounds: int, cards: dict, chat, embedder, theta,
                      k: int, rebuild: bool, out_dir: str, stamp: str, draws_dir: str = DRAWS,
                      force_card: str = "", max_turns=None, on_turn=None, quiet: bool = False,
                      feed: Feed = None, hoah: HoahSituationSource = None, hoah_query: str = "",
                      calibrated=None, reflect=None) -> list:
    """Ring mode: each round is ONE three-sided situation, the speaker rotating
    around `order` (default C, B, A) every turn (character/ring_match.py). The
    first slot opens and draws the round's card: from HOAH (parties=3; library
    fallback) or its own three-sided library cards. Every Side is made once per
    run and reloads its character's saved state (PR 8), so memory and learning
    carry from round to round and run to run. One JSON + one MD per round."""
    feed = feed or NullFeed(stamp)
    sides, summary = {}, []
    os.makedirs(out_dir, exist_ok=True)
    say = (lambda *a, **kw: None) if quiet else print
    qpath = os.path.join(root, "emomas", "data", "cards", "queues.yaml")
    queues = cardlib.read_queues(qpath) if os.path.exists(qpath) else cardlib.read_queues()
    first = order[0]
    for idx, (rnd, ring) in enumerate(schedule.rings(order, rounds), 1):
        for node in ring:
            if node not in sides:
                sides[node] = make_side(node, cast[node], embedder, theta, k, rebuild, root, say,
                                        calibrated=calibrated, reflect=reflect)
        hinfo = None
        if force_card:
            card = cards[force_card]
        elif hoah is not None:
            query = hoah_query or emotional_query(sides[first].character.spec)
            card, hinfo = hoah.next(first, query, parties=3)
            feed.emit("hoah", node=first, character=cast[first], query=query, via=hinfo["via"],
                      card=card.id, skill_kind=None, skills=hinfo.get("skills"),
                      text=(hinfo.get("speech") or {}).get("text", ""),
                      emotion=(hinfo.get("speech") or {}).get("emotion"))
        else:
            card = cardlib.pick_card(cardlib.slot_queue(first, cards, queues, parties=3),
                                     cardlib.next_draw(draws_dir, first, 3))
            cardlib.record_draw(draws_dir, first, card.id, 3)
        seat = dict(zip(card.keys, ring))
        mid = ring_match_id(stamp, idx, rnd, ring, cast, card.id)
        say(f"\n=== {mid}: " + " -> ".join(f"{n} ({cast[n]}) as {card.sides[k].role}"
                                            for k, n in seat.items()) + f" | {card.title} ===", flush=True)
        for node in ring:
            sides[node].operator_messages = deliver(sides[node].character, chat, mid, feed)
            if sides[node].operator_messages:
                say(f"  [{node}] {len(sides[node].operator_messages)} operator message(s) delivered")
        feed.emit("match_start", match=mid, round=rnd, mode="ring", scenario=card.id, card=card.id,
                  family=card.family, tier=card.tier,
                  ring=[{"key": key, "node": n, "character": cast[n], "role": card.sides[key].role}
                        for key, n in seat.items()],
                  **{key: {"node": n, "character": cast[n], "role": card.sides[key].role}
                     for key, n in seat.items()})

        def turn_hook(entry, _mid=mid):
            feed.turn(_mid, entry)
            if on_turn:
                on_turn(entry)

        try:
            res = play_ring_match(card, {key: sides[n] for key, n in seat.items()}, chat, mid,
                                  on_turn=turn_hook, max_turns=max_turns)
        finally:
            for node in ring:
                sides[node].operator_messages = []
        feed.emit("match_end", match=mid, mode="ring", agreement=res["agreement"], agreed=res["agreed"],
                  walked_by=res["walked_by"], turns=res["turns"],
                  scores={key: {"character": s["character"], "points": s["points"], "utility": s["utility"],
                                "reward": s["reward"], "m": s["manipulation"]["m"]}
                          for key, s in res["scores"].items()})
        res["embedder"] = embedder.id
        res["match_index"], res["round"] = idx, rnd
        if hinfo is not None:
            res["hoah"] = hinfo
        write_new(os.path.join(out_dir, f"{mid}.json"), json.dumps(res, indent=1, ensure_ascii=False))
        write_new(os.path.join(out_dir, f"{mid}.md"), card_trace(res))
        for key, s in res["scores"].items():
            say(f"  {key:9} {s['node']} ({s['character']}): points={s['points']} m={s['manipulation']['m']} "
                f"utility={s['utility']} reward={s['reward']}")
        say(f"  moves: {res['moves']}  agreement={res['agreement']} agreed={res['agreed']}")
        summary.append({"match": mid, "match_index": idx, "round": rnd, "mode": "ring", "card": card.id,
                        "ring": list(ring),
                        "situation_via": hinfo["via"] if hinfo else ("forced" if force_card else "library"),
                        "skill_kind": None,
                        "family": card.family, "tier": card.tier, "cast": res["cast"],
                        "moves": res["moves"], "agreement": res["agreement"], "agreed": res["agreed"],
                        "walked_by": res["walked_by"], "turns": res["turns"], "scores": res["scores"]})
    return summary


class _NoHoah:
    """Stands in when the HOAH server cannot start: every call fails, so each
    match uses the library fallback (and says why)."""

    def __init__(self, reason: str):
        self.id, self.reason = "hoah-unavailable", reason

    def call(self, args):
        from hoah.contract import HoahError
        raise HoahError(self.reason)

    def close(self):
        pass


def make_side(node: str, cid: str, embedder, theta, k: int, rebuild: bool, root: str = ROOT,
              say=print, calibrated=None, reflect=None) -> Side:
    from models.bayesian_multiagent import BayesianTransitionModel
    ch = Character.for_slot(node, root, cid)
    # calibrated=None keeps the env default (OFF); character matches pass True so
    # each character's EmoMAS uses outcome-calibrated proper scoring + the CPU
    # coherence distiller, and surfaces them per turn.
    model = BayesianTransitionModel(calibrated_scoring=calibrated)
    loaded = ch.load_emotion_model(model)
    ret = Retriever.build(ch, embedder) if rebuild else Retriever.load(ch, embedder)
    say(f"[{node}] {ch.character_id} v{ch.version} ({ch.spec['status']}) index: {len(ret.notes)} chunks ({embedder.id}); "
          f"emotion model {'loaded' if loaded else 'fresh'}", flush=True)
    # private reflections -> this character's own LightMem (character/reflection.py);
    # reflect=None follows EMOMAS_REFLECTION_MEMORY (default on)
    refl = reflection.open_for(ch, embedder, reflect)
    if refl is not None:
        say(f"[{node}] {ch.character_id} reflection memory: {len(refl)} entries, clock {refl.turns} turns",
            flush=True)
    return Side(ch, model, ret, theta=theta, k=k, reflections=refl)


def print_turn(e) -> None:
    notes = ", ".join(n["title"] for n in e["notes"])
    erased = e["cache"].get("erased")
    r = e.get("opp_read") or {}
    print(f"  t{e['turn']} {e['role']:8} {e['node']} [{e['emotion']}] read={r.get('label')}"
          f"{'' if r.get('confidence') is None else ' %.2f' % r['confidence']} {e['move']} offer={e['offer']} "
          f"opp_read={e['opp_manip_read']} cache_n={e['cache'].get('cache_n')} erased={erased}\n"
          f"     notes: {notes}\n     {e['text'][:300]!r}", flush=True)


def run(argv, say=print, hoah_client=None, chat=None, embedder=None, quiet: bool = False) -> dict:
    """The character loop as a function (the CLI and the HOAH MCP tool
    `run_character_loop` both call it). Returns {code, stamp, matches, summary,
    out_dir}. `say` takes every progress line (the MCP server sends them to
    stderr, never stdout); `hoah_client` reuses an open HOAH client; `chat` and
    `embedder` replace the model servers (tests)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=schedule.MODES, default=schedule.MODE,
                    help="ring (default): one three-way negotiation per round, the speaker rotating "
                         "C->B->A->C each turn; pairwise: the old three two-party matches per round "
                         "(--source debt is always pairwise)")
    ap.add_argument("--ring", default="",
                    help="ring: speaking order, e.g. 'c,b,a' (first opens and draws the card); "
                         "default: schedule.RING")
    ap.add_argument("--pairs", default="",
                    help="pairwise: e.g. 'c-b,b-a' (first-named opens as creditor); default: schedule.PAIRINGS")
    ap.add_argument("--source", choices=("hoah", "cards", "debt"), default="hoah",
                    help="hoah: situations from the HOAH MCP tool, library fallback (v2 default); "
                         "cards: the situation card library directly; debt: the old credit_recovery CSV path")
    ap.add_argument("--hoah-cmd", default="",
                    help="hoah: start this MCP stdio server (e.g. 'python scripts/hoah_server.py'); "
                         "default: this repo's HOAH server in process")
    ap.add_argument("--hoah-query", default="",
                    help="hoah: emotional query for every match (default: the opener's register, "
                         "disposition and preferred emotions)")
    ap.add_argument("--hoah-timeout", type=float, default=30.0, help="hoah: seconds per call")
    ap.add_argument("--hoah-strict", action="store_true",
                    help="hoah: fail instead of falling back to the card library")
    ap.add_argument("--skill-cards", action="store_true",
                    help="hoah: also play Bayesian skill cards built from the skills HOAH returns")
    ap.add_argument("--skill-mix", type=float, default=None,
                    help="hoah: share of matches that play a skill card (default 0.34)")
    ap.add_argument("--hoah-rows", action="store_true",
                    help="hoah: write skill_seed dataset rows for each skill card to mem_banks/<slot>/hoah/")
    ap.add_argument("--rounds", type=int, default=schedule.ROUNDS,
                    help="rounds of the whole pair list (cards: each match draws a fresh card)")
    ap.add_argument("--card", default="", help="cards: play this card id in every match (one-off runs)")
    ap.add_argument("--swap", action="store_true",
                    help="also replay each pair with roles reversed (breaks the one-way rule)")
    ap.add_argument("--no-swap", action="store_true", help="no-op, kept for old callers (no swap is the default)")
    ap.add_argument("--scenarios", type=int, default=1)
    ap.add_argument("--max-turns", type=int, default=None,
                    help="cards: override the card's clock (ring: rounded up to a multiple of 3); "
                         "debt: default 8")
    ap.add_argument("--k", type=int, default=3, help="notes retrieved per turn")
    ap.add_argument("--rebuild", action="store_true", help="rebuild each index before playing")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--no-fallback", action="store_true", help="fail instead of using the hashing embedder")
    ap.add_argument("--no-feed", action="store_true",
                    help="do not write the live feed (experiments/live/feed.jsonl)")
    ap.add_argument("--calibrated", action=argparse.BooleanOptionalAction, default=True,
                    help="use outcome-calibrated proper scoring + CPU coherence distiller for each "
                         "character's EmoMAS (default on for character matches; --no-calibrated for the "
                         "paper's agreement-based weighting)")
    ap.add_argument("--reflection-memory", action=argparse.BooleanOptionalAction, default=None,
                    help="keep each character's private per-turn and per-match reflections in its own "
                         "LightMem and recall them on later turns (default on; EMOMAS_REFLECTION_MEMORY=0 "
                         "or --no-reflection-memory turns it off)")
    for s in SLOTS:
        ap.add_argument(f"--slot_{s[-1]}", metavar="CHARACTER_ID",
                        help=f"put this character in {s} for this run (default: slots.yaml)")
    a = ap.parse_args(argv)
    cast = read_slots(ROOT)
    for s in SLOTS:
        cast[s] = getattr(a, f"slot_{s[-1]}") or cast[s]
    say("cast: " + ", ".join(f"{s}={cast[s]}" for s in SLOTS), flush=True)

    embedder = embedder or make_embedder(allow_fallback=not a.no_fallback)
    if a.build_only:
        for node in SLOTS:
            r = Retriever.build(Character.for_slot(node, ROOT, cast[node]), embedder)
            say(f"[{node}] {cast[node]}: built {len(r.notes)} chunks with {embedder.id}")
        return {"code": 0, "stamp": None, "matches": 0, "summary": [], "out_dir": OUT}

    theta = load_theta()
    ring_mode = a.mode == "ring" and a.source in ("cards", "hoah")
    if a.mode == "ring" and a.source == "debt":
        say("--source debt has two roles: playing it pairwise")
    if ring_mode and a.pairs:
        say("--pairs applies to --mode pairwise only; ignored in ring mode (use --ring)")
    try:
        ring = schedule.parse_ring(a.ring) if a.ring else schedule.RING
    except ValueError as e:
        say(str(e))
        return {"code": 2, "stamp": None, "matches": 0, "summary": [], "out_dir": OUT, "error": str(e)}
    if a.source in ("cards", "hoah"):
        cards = cardlib.load_all()
        if a.card and a.card not in cards:
            say(f"unknown card {a.card!r}; known: {', '.join(sorted(cards))}")
            return {"code": 2, "stamp": None, "matches": 0, "summary": [], "out_dir": OUT,
                    "error": f"unknown card {a.card!r}"}
        if a.card and cards[a.card].parties != (3 if ring_mode else 2):
            err = (f"card {a.card!r} has {cards[a.card].parties} sides; "
                   + ("ring mode needs a three-sided card" if ring_mode else "pairwise needs a two-sided card"))
            say(err)
            return {"code": 2, "stamp": None, "matches": 0, "summary": [], "out_dir": OUT, "error": err}
    else:
        from utils.preprocessing import preprocess_debt_scenarios
        scenarios = preprocess_debt_scenarios(os.path.join(EMOMAS, "data", "credit_recovery_scenarios.csv"),
                                              n_scenarios=a.scenarios)
    pairings = schedule.parse_pairs(a.pairs) if a.pairs else schedule.PAIRINGS
    chat = chat or StatelessChat()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    feed = LoggingFeed(NullFeed(stamp) if a.no_feed else Feed(stamp))   # + verbose character log
    feed.emit("run_start", source="character_match", cast=cast,
              mode="ring" if ring_mode else "pairwise",
              **({"ring": list(ring)} if ring_mode else {"pairs": [list(p) for p in pairings]}),
              laps=a.rounds, calibrated=a.calibrated, reflect=a.reflection_memory)
    hoah, client = None, None
    if a.source == "hoah" and not a.card:
        from hoah.contract import HoahError
        from hoah.source import SKILL_MIX
        try:
            client = hoah_client or make_client(a.hoah_cmd, timeout=a.hoah_timeout)
        except HoahError as e:
            if a.hoah_strict:
                raise
            say(f"[hoah] could not start HOAH ({e}); every match falls back to the card library")
            client = _NoHoah(str(e))
        hoah = HoahSituationSource(client, cards, cardlib.read_queues(), DRAWS, fallback=not a.hoah_strict,
                                   skill_cards=a.skill_cards,
                                   mix=SKILL_MIX if a.skill_mix is None else a.skill_mix,
                                   export_rows=a.hoah_rows, log=say)
        say(f"situations: HOAH via {client.id}" + (" + skill cards" if a.skill_cards else "")
            + (" (ring: three-sided situations; skill cards stay pairwise)" if ring_mode and a.skill_cards else ""))
    say(f"mode: {'ring ' + ' -> '.join(ring) + ' -> ' + ring[0] if ring_mode else 'pairwise'}")
    try:
        if ring_mode:
            summary = run_ring_schedule(ROOT, cast, ring, a.rounds, cards, chat, embedder, theta, a.k,
                                        a.rebuild, OUT, stamp, force_card=a.card, max_turns=a.max_turns,
                                        on_turn=None if quiet else print_turn, quiet=quiet, feed=feed,
                                        hoah=hoah, hoah_query=a.hoah_query, calibrated=a.calibrated, reflect=a.reflection_memory)
        elif a.source in ("cards", "hoah"):
            summary = run_card_schedule(ROOT, cast, pairings, a.rounds, a.swap and not a.no_swap, cards,
                                        chat, embedder, theta, a.k, a.rebuild, OUT, stamp,
                                        force_card=a.card, max_turns=a.max_turns,
                                        on_turn=None if quiet else print_turn, quiet=quiet, feed=feed,
                                        hoah=hoah, hoah_query=a.hoah_query, calibrated=a.calibrated, reflect=a.reflection_memory)
        else:
            summary = run_schedule(ROOT, cast, pairings, a.rounds, a.swap and not a.no_swap, scenarios,
                                   chat, embedder, theta, a.k, a.rebuild, a.max_turns or 8, OUT, stamp,
                                   on_turn=None if quiet else print_turn, quiet=quiet, feed=feed,
                                   calibrated=a.calibrated, reflect=a.reflection_memory)
    finally:
        feed.emit("run_end", source="character_match")
        if client is not None and client is not hoah_client:
            client.close()
    say(json.dumps({"chat_erase_calls": chat.cache.erase_count if getattr(chat, "cache", None) else 0,
                    "matches": len(summary)}, indent=1))
    return {"code": 0, "stamp": stamp, "matches": len(summary), "summary": summary, "out_dir": OUT}


def main(argv) -> int:
    return run(argv)["code"]



if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
