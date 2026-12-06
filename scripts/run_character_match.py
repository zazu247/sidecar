"""
Stage 1 character matches on the host (proposals/character_dialogue/DESIGN.md).

Two characters negotiate a debt scenario turn by turn; each has its own prompt,
RAG index, emotion model and manipulation read, all saved under
mem_banks/<slot>/<character_id>/. Which character sits in which slot comes from
slots.yaml (or --slot_a/--slot_b/--slot_c for this run only); which slots meet
comes from emomas/character/schedule.py.

  # servers: chat on :8080, embeddings on :8081 (llama-server, see DESIGN.md)
  $env:LLM_SERVER='llamacpp'; $env:VLLM_ENDPOINT='http://127.0.0.1:8080/v1'
  $env:VLLM_MODEL='qwen2.5-7b-instruct'; $env:EMBED_ENDPOINT='http://127.0.0.1:8081/v1'
  python scripts/run_character_match.py                      # default: C->B, B->A, A->C x2
  python scripts/run_character_match.py --pairs c-b --rounds 1 --slot_b example_experimental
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

from character import schedule  # noqa: E402
from character.character import SLOTS, Character, read_slots  # noqa: E402
from character.embedder import make_embedder  # noqa: E402
from character.feed import Feed, NullFeed  # noqa: E402
from character.inbox import deliver  # noqa: E402
from character.llm import StatelessChat  # noqa: E402
from character.manipulation import load_theta  # noqa: E402
from character.match import Side, play_match, trace_markdown  # noqa: E402
from character.retriever import Retriever  # noqa: E402

OUT = os.path.join(EMOMAS, "results", "character_matches")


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
                 on_turn=None, quiet: bool = False, feed: Feed = None) -> list:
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
                sides[node] = make_side(node, cast[node], embedder, theta, k, rebuild, root, say)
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


def make_side(node: str, cid: str, embedder, theta, k: int, rebuild: bool, root: str = ROOT,
              say=print) -> Side:
    from models.bayesian_multiagent import BayesianTransitionModel
    ch = Character.for_slot(node, root, cid)
    model = BayesianTransitionModel()
    loaded = ch.load_emotion_model(model)
    ret = Retriever.build(ch, embedder) if rebuild else Retriever.load(ch, embedder)
    say(f"[{node}] {ch.character_id} v{ch.version} ({ch.spec['status']}) index: {len(ret.notes)} chunks ({embedder.id}); "
          f"emotion model {'loaded' if loaded else 'fresh'}", flush=True)
    return Side(ch, model, ret, theta=theta, k=k)


def print_turn(e) -> None:
    notes = ", ".join(n["title"] for n in e["notes"])
    erased = e["cache"].get("erased")
    r = e.get("opp_read") or {}
    print(f"  t{e['turn']} {e['role']:8} {e['node']} [{e['emotion']}] read={r.get('label')}"
          f"{'' if r.get('confidence') is None else ' %.2f' % r['confidence']} {e['move']} offer={e['offer']} "
          f"opp_read={e['opp_manip_read']} cache_n={e['cache'].get('cache_n')} erased={erased}\n"
          f"     notes: {notes}\n     {e['text'][:300]!r}", flush=True)


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="",
                    help="e.g. 'c-b,b-a' (first-named opens as creditor); default: schedule.PAIRINGS")
    ap.add_argument("--rounds", type=int, default=schedule.LAPS, help="laps of the whole pair list")
    ap.add_argument("--swap", action="store_true",
                    help="also replay each pair with roles reversed (breaks the one-way rule)")
    ap.add_argument("--no-swap", action="store_true", help="no-op, kept for old callers (no swap is the default)")
    ap.add_argument("--scenarios", type=int, default=1)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--k", type=int, default=3, help="notes retrieved per turn")
    ap.add_argument("--rebuild", action="store_true", help="rebuild each index before playing")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--no-fallback", action="store_true", help="fail instead of using the hashing embedder")
    ap.add_argument("--no-feed", action="store_true",
                    help="do not write the live feed (experiments/live/feed.jsonl)")
    for s in SLOTS:
        ap.add_argument(f"--slot_{s[-1]}", metavar="CHARACTER_ID",
                        help=f"put this character in {s} for this run (default: slots.yaml)")
    a = ap.parse_args(argv)
    cast = read_slots(ROOT)
    for s in SLOTS:
        cast[s] = getattr(a, f"slot_{s[-1]}") or cast[s]
    print("cast: " + ", ".join(f"{s}={cast[s]}" for s in SLOTS), flush=True)

    embedder = make_embedder(allow_fallback=not a.no_fallback)
    if a.build_only:
        for node in SLOTS:
            r = Retriever.build(Character.for_slot(node, ROOT, cast[node]), embedder)
            print(f"[{node}] {cast[node]}: built {len(r.notes)} chunks with {embedder.id}")
        return 0

    from utils.preprocessing import preprocess_debt_scenarios
    scenarios = preprocess_debt_scenarios(os.path.join(EMOMAS, "data", "credit_recovery_scenarios.csv"),
                                          n_scenarios=a.scenarios)
    theta = load_theta()
    pairings = schedule.parse_pairs(a.pairs) if a.pairs else schedule.PAIRINGS
    chat = StatelessChat()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    feed = NullFeed(stamp) if a.no_feed else Feed(stamp)
    feed.emit("run_start", source="character_match", cast=cast,
              pairs=[list(p) for p in pairings], laps=a.rounds)
    try:
        summary = run_schedule(ROOT, cast, pairings, a.rounds, a.swap and not a.no_swap, scenarios,
                               chat, embedder, theta, a.k, a.rebuild, a.max_turns, OUT, stamp,
                               on_turn=print_turn, feed=feed)
    finally:
        feed.emit("run_end", source="character_match")
    print(json.dumps({"chat_erase_calls": chat.cache.erase_count if chat.cache else 0,
                      "matches": len(summary)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
