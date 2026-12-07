"""
Give the three emowrap characters any task: it is split into three parts, each
done by the best-suited character, and merged into one answer. Each character's
emowrap effect (its answer vs. the same agent without it, blind-judged) is
recorded and steers future assignments. Design: emomas/orchestrator/.

  python scripts/orchestrate.py "Plan a fair repayment schedule for a bakery's overdue invoices"
  python scripts/orchestrate.py --task-file task.txt
  python scripts/orchestrate.py --effects            # what each character's emowrap has done so far
  python scripts/orchestrate.py --preset base --set slots.b=example_experimental "..."

Servers come from the same presets as scripts/run_experiment.py (base.yaml by
default): a server already answering is used, otherwise it is started and
stopped afterwards (servers.manage: false only checks). The cast is the
preset's slots. Learned state is never reset here; the effect ledgers live in
mem_banks/<slot>/<character>/orchestrator_effects.jsonl.

Measurement switches (PR 2 review fixes; all off by default, see
emomas/orchestrator/config.py): --preset orchestrator_measured turns on the
neutral rewrite, blindness check, A/A noise pairs, measured noise and the
operator-message exclusion; single switches with --set orchestrator.<name>=...
--effects also prints the diagnostics: measured noise, how often the judge
could tell the persona apart, truncation per arm.

Output: experiments/results/orchestrator/<task_id>/result.json and result.md.
Follow it live with `python scripts/listen.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "emomas"), ROOT, os.path.join(ROOT, "scripts")]

import run_experiment as rx  # noqa: E402
from character.character import SLOTS, Character  # noqa: E402
from character.feed import Feed, NullFeed  # noqa: E402
from orchestrator import (Agent, ConfigError, EffectLedger, MeasureConfig, Orchestrator,  # noqa: E402
                          diagnostics)
from orchestrator.effects import NOISE_VAR, measured_noise_var  # noqa: E402
from orchestrator.planner import PlanError  # noqa: E402

OUT = os.path.join(rx.RESULTS, "orchestrator")


def measure_from(cfg: Dict) -> MeasureConfig:
    return MeasureConfig.from_dict(cfg.get("orchestrator"))


def cast_from(cfg: Dict) -> Dict[str, str]:
    return {f"node_{s}": cfg["slots"][s] for s in rx.SLOT_KEYS}


def print_effects(cast: Dict[str, str], measure: MeasureConfig) -> None:
    ledgers = [EffectLedger(Character.for_slot(slot, ROOT, cast[slot])) for slot in SLOTS]
    noise = NOISE_VAR
    if measure.noise == "measured":
        noise = measured_noise_var(r for led in ledgers for r in led.records())[0]
    print("Emowrap effect per character (judge points / 10; + helps, - hurts):")
    print(f"switches: {measure.as_dict()}")
    for slot, led in zip(SLOTS, ledgers):
        ch = led.character
        summary = led.summary(measure, noise)
        print(f"\n{slot} {ch.character_id}:")
        for cat, p in summary.items():
            if p["n"] == 0 and cat == "all":
                print("  no parts measured yet")
                continue
            print(f"  {cat:14} mean {p['mean']:+.3f}  sd {p['sd']:.3f}  over {p['n']} part(s)")
    d = diagnostics(ledgers)
    nz, bl, tr = d["noise"], d["blindness"], d["truncated"]
    print("\nHow far to trust these numbers:")
    print(f"  noise: {nz['aa_pairs']} A/A pair(s); "
          + (f"measured sd {nz['sd']:.3f} per part" if nz["measured"]
             else f"too few to measure, assumed sd {nz['fixed_var'] ** 0.5:.3f}"))
    if bl["checks"]:
        print(f"  blindness: judge spotted the persona in {bl['persona_guessed']:.0%} of "
              f"{bl['checks']} check(s) (50% = blind)")
    else:
        print("  blindness: not checked yet (orchestrator.blind_check)")
    fmt = lambda x: "n/a" if x is None else f"{x:.0%}"  # noqa: E731
    print(f"  cut off at max_tokens: with emowrap {fmt(tr['with'])}, without {fmt(tr['without'])}")
    print(f"  rows with operator messages: {d['operator_rows']}; "
          f"with a fallback category: {d['fallback_rows']}")


def markdown(res: Dict) -> str:
    out = [f"# Task {res['task_id']}", "", res["task"].strip(), "", "## Final answer", "",
           res["final"].strip(), "", "## Parts", ""]
    for p in res["parts"]:
        eff = "not judged" if p["effect"] is None else (
            f"with emowrap {p['score_with']:.1f}/10, without {p['score_without']:.1f}/10, "
            f"effect {p['effect']:+.2f}")
        out += [f"### {p['part']}. {p['title']} [{p['category']}] by {p['character']} ({p['node']})",
                "", p["instructions"], "", f"*{eff}*", "", p["with_emowrap"].strip(), ""]
    out += ["## Effect so far", ""]
    for cid, cats in res["effects"].items():
        line = ", ".join(f"{c} {v['mean']:+.2f} (n={v['n']})" for c, v in cats.items())
        out.append(f"- {cid}: {line}")
    return "\n".join(out) + "\n"


def ensure_servers(cfg: Dict, run_dir: str) -> Dict[str, subprocess.Popen]:
    procs: Dict[str, subprocess.Popen] = {}
    servers = cfg["servers"]
    for name in ("chat", "embed"):
        srv = servers[name]
        if rx.healthy(srv):
            print(f"[servers] {name} already up at {rx.base_url(srv)}", flush=True)
            continue
        if not servers.get("manage", True):
            raise rx.RunError(f"{name} server is not answering at {rx.base_url(srv)}/health "
                              "and servers.manage is false")
        procs[name] = rx.start_server(name, srv, run_dir)
        rx.wait_healthy(name, srv, procs[name], run_dir)
    return procs


def run(cfg: Dict, task: str, args) -> int:
    task_id = time.strftime("%Y%m%d_%H%M%S") + "_task"
    run_dir = os.path.join(OUT, task_id)
    os.makedirs(run_dir, exist_ok=False)
    cast = cast_from(cfg)
    procs: Dict[str, subprocess.Popen] = {}
    feed = NullFeed(task_id) if args.no_feed else Feed(task_id)
    feed.emit("run_start", source="orchestrator", cast=cast, task=task[:500])
    try:
        procs = ensure_servers(cfg, run_dir)
        os.environ.update({k: v for k, v in rx.match_env(cfg).items()
                           if k in ("LLM_SERVER", "VLLM_ENDPOINT", "VLLM_MODEL",
                                    "EMBED_ENDPOINT", "EMBED_MODEL")})
        from character.embedder import make_embedder
        from character.llm import StatelessChat
        from character.retriever import Retriever
        embedder = make_embedder()
        agents = []
        for slot in SLOTS:
            ch = Character.for_slot(slot, ROOT, cast[slot])
            agents.append(Agent(ch, Retriever.load(ch, embedder)))
        orch = Orchestrator(StatelessChat(), agents, feed, k=args.k,
                            explore_weight=args.explore, seed=cfg["run"].get("seed"),
                            measure=measure_from(cfg))
        res = orch.run(task, task_id)
        with open(os.path.join(run_dir, "result.json"), "x", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1, ensure_ascii=False)
        md = os.path.join(run_dir, "result.md")
        with open(md, "x", encoding="utf-8") as fh:
            fh.write(markdown(res))
        feed.emit("orch_final", task=task_id, path=md)
        print(res["final"])
        print(f"\n[orchestrator] full record: {md}")
        return 0
    except (rx.RunError, PlanError) as e:
        print(f"[error] {e}", file=sys.stderr, flush=True)
        return 1
    finally:
        feed.emit("run_end", source="orchestrator")
        rx.stop_servers(procs)


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="Split a task across the three emowrap characters.")
    ap.add_argument("task", nargs="*", help="the task (quote it)")
    ap.add_argument("--task-file", help="read the task from this file instead")
    ap.add_argument("--preset", action="append", default=[], help="preset(s) for servers and slots")
    ap.add_argument("--set", action="append", default=[], metavar="KEY.PATH=VALUE")
    ap.add_argument("--k", type=int, default=3, help="notes retrieved per part (0 = none)")
    ap.add_argument("--explore", type=float, default=1.0,
                    help="weight of the sampled emowrap effect against the planner's fit")
    ap.add_argument("--effects", action="store_true", help="print the learned effects and exit")
    ap.add_argument("--no-feed", action="store_true", help="do not write the live feed")
    args = ap.parse_args(argv)
    try:
        cfg = rx.resolve(args.preset, args.set)
        measure_from(cfg)
    except (rx.RunError, ConfigError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2
    if args.effects:
        print_effects(cast_from(cfg), measure_from(cfg))
        return 0
    if args.task_file:
        with open(args.task_file, "r", encoding="utf-8") as fh:
            task = fh.read()
    else:
        task = " ".join(args.task)
    if not task.strip():
        ap.error("give a task, or --task-file, or --effects")
    return run(cfg, task, args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
