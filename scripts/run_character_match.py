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
from character.llm import StatelessChat  # noqa: E402
from character.manipulation import load_theta  # noqa: E402
from character.match import Side, play_match, trace_markdown  # noqa: E402
from character.retriever import Retriever  # noqa: E402

OUT = os.path.join(EMOMAS, "results", "character_matches")


def make_side(node: str, cid: str, embedder, theta, k: int, rebuild: bool) -> Side:
    from models.bayesian_multiagent import BayesianTransitionModel
    ch = Character.for_slot(node, ROOT, cid)
    model = BayesianTransitionModel()
    loaded = ch.load_emotion_model(model)
    ret = Retriever.build(ch, embedder) if rebuild else Retriever.load(ch, embedder)
    print(f"[{node}] {ch.character_id} v{ch.version} ({ch.spec['status']}) index: {len(ret.notes)} chunks ({embedder.id}); "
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
    sides = {}
    chat = StatelessChat()
    os.makedirs(OUT, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    summary = []
    for rnd, cred, debt in schedule.matches(pairings, a.rounds, swap_roles=a.swap and not a.no_swap):
        for node in (cred, debt):
            if node not in sides:
                sides[node] = make_side(node, cast[node], embedder, theta, a.k, a.rebuild)
        for sc in scenarios:
            mid = f"{stamp}_r{rnd}_{cred}-{cast[cred]}_vs_{debt}-{cast[debt]}_{sc['id']}"
            print(f"\n=== {mid}: {cred} ({cast[cred]}) creditor vs {debt} ({cast[debt]}) debtor ===",
                  flush=True)
            res = play_match(sc, sides[cred], sides[debt], chat, mid, max_turns=a.max_turns,
                             on_turn=print_turn)
            res["embedder"] = embedder.id
            with open(os.path.join(OUT, f"{mid}.json"), "w", encoding="utf-8") as fh:
                json.dump(res, fh, indent=1, ensure_ascii=False)
            with open(os.path.join(OUT, f"{mid}.md"), "w", encoding="utf-8") as fh:
                fh.write(trace_markdown(res))
            for role, s in res["scores"].items():
                print(f"  {role:8} {s['node']} ({s['character']}): m={s['manipulation']['m']} utility={s['utility']} "
                      f"reward={s['reward']}")
            print(f"  moves: {res['moves']}  agreement={res['agreement']} agreed={res['agreed']}")
            summary.append({"match": mid, "cast": res["cast"], "moves": res["moves"], "agreement": res["agreement"], "agreed": res["agreed"],
                            "turns": res["turns"], "scores": res["scores"]})
    print(json.dumps({"chat_erase_calls": chat.cache.erase_count if chat.cache else 0,
                      "matches": len(summary)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
