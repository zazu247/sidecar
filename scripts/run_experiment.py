"""
Config/preset-driven experiment runner: a thin wrapper around
scripts/run_character_match.py (which holds all match logic).

  python scripts/run_experiment.py --preset base --dry-run
  python scripts/run_experiment.py --preset no_retrieval
  python scripts/run_experiment.py --sweep base,no_retrieval,high_rounds
  python scripts/run_experiment.py --preset base --set match.k=5 --set slots.b=example_experimental

Config = experiments/presets/base.yaml, deep-merged with each --preset in order,
then with the sweep entry (if any), then with every --set key.path=value.

Per run: keep every character's learned state (archive it only if run.reset_at_start,
a one-off opt-in; the default is false so memory carries across rounds and runs), start (or just check) the two
llama-servers, run the whole match matrix in ONE run_character_match.py call (so
learning carries across matches), then copy its result JSONs into
experiments/results/<run_id>/ and append one row per match to
experiments/results/results.jsonl. Servers this runner started are stopped on exit.

Python 3.9 compatible; needs pyyaml. Run with the repo .venv.
"""

import argparse
import copy
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRESETS = os.path.join(ROOT, "experiments", "presets")
RESULTS = os.path.join(ROOT, "experiments", "results")
MATCH_SCRIPT = os.path.join(ROOT, "scripts", "run_character_match.py")
MATCH_OUT = os.path.join(ROOT, "emomas", "results", "character_matches")
MEM_BANKS = os.path.join(ROOT, "mem_banks")
SLOT_KEYS = ("a", "b", "c")
HEALTH_TIMEOUT = 120.0


class RunError(RuntimeError):
    pass


# ------------------------------------------------------------------ config
def deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_preset(name: str) -> Dict[str, Any]:
    path = os.path.join(PRESETS, f"{name}.yaml")
    if not os.path.isfile(path):
        have = sorted(os.path.splitext(f)[0] for f in os.listdir(PRESETS) if f.endswith(".yaml"))
        raise RunError(f"no preset {name!r} at {path} (have: {', '.join(have)})")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise RunError(f"{path}: must be a mapping")
    return data


def apply_set(cfg: Dict[str, Any], expr: str) -> None:
    if "=" not in expr:
        raise RunError(f"--set {expr!r}: expected key.path=value")
    path, raw = expr.split("=", 1)
    keys = [k for k in path.strip().split(".") if k]
    if not keys:
        raise RunError(f"--set {expr!r}: empty key path")
    value = yaml.safe_load(raw) if raw.strip() else ""
    node = cfg
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def resolve(presets: List[str], sets: List[str]) -> Dict[str, Any]:
    cfg = load_preset("base")
    for p in presets:
        if p != "base":
            cfg = deep_merge(cfg, load_preset(p))
    for s in sets:
        apply_set(cfg, s)
    validate(cfg)
    return cfg


def validate(cfg: Dict[str, Any]) -> None:
    errs = []
    for sec in ("run", "slots", "match", "servers"):
        if not isinstance(cfg.get(sec), dict):
            errs.append(f"missing section {sec!r}")
    if errs:
        raise RunError("; ".join(errs))
    for s in SLOT_KEYS:
        if not isinstance(cfg["slots"].get(s), str) or not cfg["slots"][s]:
            errs.append(f"slots.{s} must be a character id")
    m = cfg["match"]
    for k in ("rounds", "scenarios", "max_turns", "k"):
        if not isinstance(m.get(k), int) or isinstance(m.get(k), bool) or m[k] < 0:
            errs.append(f"match.{k} must be a non-negative integer; got {m.get(k)!r}")
    if not isinstance(m.get("pairs"), str) or not m["pairs"].strip():
        errs.append("match.pairs must be a string like 'a-b,b-c'")
    if m.get("mode") not in (None, "ring", "pairwise"):
        errs.append(f"match.mode must be ring or pairwise; got {m.get('mode')!r}")
    if m.get("ring") is not None and (not isinstance(m["ring"], str) or len(
            {p.strip() for p in m["ring"].replace("-", ",").split(",") if p.strip()}) != 3):
        errs.append("match.ring must name three different slots, like 'c,b,a'")
    for name in ("chat", "embed"):
        srv = cfg["servers"].get(name)
        if not isinstance(srv, dict):
            errs.append(f"missing servers.{name}")
            continue
        for k in ("host", "port", "model_name"):
            if k not in srv:
                errs.append(f"servers.{name}.{k} missing")
    lrn = cfg.get("learning") or {}
    if not isinstance(lrn, dict):
        errs.append("learning must be a mapping")
    else:
        for k in ("step_reward", "double_q"):
            if k in lrn and not isinstance(lrn[k], bool):
                errs.append(f"learning.{k} must be true or false; got {lrn[k]!r}")
        if lrn.get("gap_tiers", 2) not in (2, 4):
            errs.append(f"learning.gap_tiers must be 2 or 4; got {lrn.get('gap_tiers')!r}")
        for k in ("step_weight", "manip_penalty"):
            v = lrn.get(k, 0)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                errs.append(f"learning.{k} must be a number >= 0; got {v!r}")
    h = cfg.get("hoah") or {}
    if not isinstance(h, dict):
        errs.append("hoah must be a mapping")
    else:
        if h.get("source", "hoah") not in ("hoah", "cards", "debt"):
            errs.append(f"hoah.source must be hoah, cards or debt; got {h.get('source')!r}")
        for k in ("strict", "skill_cards", "rows"):
            if k in h and not isinstance(h[k], bool):
                errs.append(f"hoah.{k} must be true or false; got {h[k]!r}")
        mix = h.get("skill_mix")
        if mix is not None and (isinstance(mix, bool) or not isinstance(mix, (int, float)) or not 0 <= mix <= 1):
            errs.append(f"hoah.skill_mix must be between 0 and 1; got {mix!r}")
    if errs:
        raise RunError("invalid config:\n  - " + "\n  - ".join(errs))


# ------------------------------------------------------------------ state reset
def archive_state(cfg: Dict[str, Any], run_id: str) -> List[str]:
    moved = []
    for s in SLOT_KEYS:
        slot, cid = f"node_{s}", cfg["slots"][s]
        src_dir = os.path.join(MEM_BANKS, slot, cid)
        for fname in ("emotion_model.json", "wins.jsonl"):
            src = os.path.join(src_dir, fname)
            if os.path.isfile(src):
                dst_dir = os.path.join(MEM_BANKS, "_archive", run_id, slot, cid)
                os.makedirs(dst_dir, exist_ok=True)
                shutil.move(src, os.path.join(dst_dir, fname))
                moved.append(f"{slot}/{cid}/{fname}")
    return moved


# ------------------------------------------------------------------ servers
def base_url(srv: Dict[str, Any]) -> str:
    return f"http://{srv['host']}:{int(srv['port'])}"


def healthy(srv: Dict[str, Any], timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(base_url(srv) + "/health", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def tail(path: str, n: int = 40) -> str:
    if not os.path.isfile(path):
        return f"(no log at {path})"
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return "".join(fh.readlines()[-n:])


def check_exe(exe: str) -> None:
    if not os.path.isfile(exe):
        raise RunError(f"llama-server not found: {exe}")
    if os.path.getsize(exe) <= 0:
        raise RunError(f"llama-server at {exe} is 0 bytes; refusing to start it")


def start_server(name: str, srv: Dict[str, Any], run_dir: str) -> subprocess.Popen:
    check_exe(srv["exe"])
    if not os.path.isfile(srv["model"]):
        raise RunError(f"{name} model not found: {srv['model']}")
    extra = [str(a) for a in srv.get("extra_args", [])]
    if "--slot-save-path" in extra:
        i = extra.index("--slot-save-path")
        if i + 1 < len(extra):
            os.makedirs(extra[i + 1], exist_ok=True)
    log = os.path.join(run_dir, f"server_{name}.log")
    cmd = [srv["exe"], "-m", srv["model"], "--host", str(srv["host"]), "--port", str(srv["port"]),
           *extra, "--log-file", log]
    console = open(os.path.join(run_dir, f"server_{name}.console.log"), "w", encoding="utf-8")
    print(f"[servers] starting {name}: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd, stdout=console, stderr=subprocess.STDOUT, cwd=os.path.dirname(srv["exe"]))


def wait_healthy(name: str, srv: Dict[str, Any], proc: Optional[subprocess.Popen], run_dir: str) -> None:
    deadline = time.time() + HEALTH_TIMEOUT
    while time.time() < deadline:
        if healthy(srv):
            print(f"[servers] {name} healthy at {base_url(srv)}", flush=True)
            return
        if proc is not None and proc.poll() is not None:
            break
        time.sleep(2.0)
    why = (f"exited with code {proc.returncode}" if proc is not None and proc.poll() is not None
           else f"no 200 from {base_url(srv)}/health within {HEALTH_TIMEOUT:.0f}s")
    logs = "\n".join(f"--- {f} ---\n{tail(os.path.join(run_dir, f))}"
                     for f in (f"server_{name}.log", f"server_{name}.console.log"))
    raise RunError(f"{name} server {why}\n{logs}")


def stop_servers(procs: Dict[str, subprocess.Popen]) -> None:
    for name, p in procs.items():
        if p.poll() is None:
            print(f"[servers] stopping {name} (pid {p.pid})", flush=True)
            p.terminate()
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=10)


# ------------------------------------------------------------------ match
def match_script_accepts(flag: str) -> bool:
    with open(MATCH_SCRIPT, "r", encoding="utf-8") as fh:
        return f'"{flag}"' in fh.read()


def match_args(cfg: Dict[str, Any], seed_supported: bool) -> List[str]:
    m = cfg["match"]
    args = ["--pairs", m["pairs"], "--rounds", str(m["rounds"]), "--scenarios", str(m["scenarios"]),
            "--max-turns", str(m["max_turns"]), "--k", str(m["k"])]
    for s in SLOT_KEYS:
        args += [f"--slot_{s}", cfg["slots"][s]]
    if m.get("swap"):
        args.append("--swap")
    if m.get("mode"):
        args += ["--mode", m["mode"]]
    if m.get("ring"):
        args += ["--ring", m["ring"]]
    if cfg["run"].get("reset_at_start"):
        args.append("--rebuild")
    if seed_supported and cfg["run"].get("seed") is not None:
        args += ["--seed", str(cfg["run"]["seed"])]
    h = cfg.get("hoah") or {}
    if h.get("source"):
        args += ["--source", str(h["source"])]
    if h.get("cmd"):
        args += ["--hoah-cmd", str(h["cmd"])]
    if h.get("query"):
        args += ["--hoah-query", str(h["query"])]
    if h.get("strict"):
        args.append("--hoah-strict")
    if h.get("skill_cards"):
        args.append("--skill-cards")
        if h.get("skill_mix") is not None:
            args += ["--skill-mix", str(h["skill_mix"])]
    if h.get("rows"):
        args.append("--hoah-rows")
    return args


def match_env(cfg: Dict[str, Any]) -> Dict[str, str]:
    chat, embed = cfg["servers"]["chat"], cfg["servers"]["embed"]
    env = dict(os.environ)
    env.update({"LLM_SERVER": "llamacpp",
                "VLLM_ENDPOINT": base_url(chat) + "/v1", "VLLM_MODEL": str(chat["model_name"]),
                "EMBED_ENDPOINT": base_url(embed) + "/v1", "EMBED_MODEL": str(embed["model_name"]),
                "PYTHONIOENCODING": "utf-8"})
    if cfg["run"].get("seed") is not None:
        env["PYTHONHASHSEED"] = str(cfg["run"]["seed"])
    env.update(learning_env(cfg))
    return env


# learning.<key> -> env var read by models/q_state.LearningConfig.from_env
LEARNING_ENV = {"step_reward": "EMOMAS_STEP_REWARD", "step_weight": "EMOMAS_STEP_WEIGHT",
                "manip_penalty": "EMOMAS_MANIP_PENALTY", "double_q": "EMOMAS_DOUBLE_Q",
                "gap_tiers": "EMOMAS_GAP_TIERS"}


def learning_env(cfg: Dict[str, Any]) -> Dict[str, str]:
    """Always sets every switch, so a value left in the shell cannot leak in."""
    lrn = {"step_reward": False, "step_weight": 1.0, "manip_penalty": 0.5,
           "double_q": False, "gap_tiers": 2, **(cfg.get("learning") or {})}
    return {var: (("1" if lrn[k] else "0") if isinstance(lrn[k], bool) else str(lrn[k]))
            for k, var in LEARNING_ENV.items()}


def _pump(stream, path: str, echo) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for line in iter(stream.readline, ""):
            fh.write(line)
            fh.flush()
            echo.write(line)
            echo.flush()


def run_match(cfg: Dict[str, Any], run_dir: str, args: List[str]) -> int:
    cmd = [sys.executable, MATCH_SCRIPT, *args]
    print(f"[match] {' '.join(cmd)}", flush=True)
    p = subprocess.Popen(cmd, cwd=ROOT, env=match_env(cfg), stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    threads = [threading.Thread(target=_pump, args=(p.stdout, os.path.join(run_dir, "match.stdout.log"), sys.stdout)),
               threading.Thread(target=_pump, args=(p.stderr, os.path.join(run_dir, "match.stderr.log"), sys.stderr))]
    for t in threads:
        t.start()
    rc = p.wait()
    for t in threads:
        t.join()
    return rc


# ------------------------------------------------------------------ results
def list_match_files() -> set:
    if not os.path.isdir(MATCH_OUT):
        return set()
    return {f for f in os.listdir(MATCH_OUT) if f.endswith(".json")}


def collect(cfg: Dict[str, Any], run_id: str, preset: str, run_dir: str, new_files: List[str]) -> List[Dict]:
    out_dir = os.path.join(run_dir, "matches")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for fname in sorted(new_files):
        src = os.path.join(MATCH_OUT, fname)
        md = src[:-5] + ".md"                      # readable per-turn trace, if written
        for f in [src] + ([md] if os.path.exists(md) else []):
            dst = os.path.join(out_dir, os.path.basename(f))
            if os.path.exists(dst):
                raise RunError(f"refusing to overwrite {dst}")
            shutil.copy2(f, dst)
        with open(src, "r", encoding="utf-8") as fh:
            res = json.load(fh)
        rnd = re.search(r"_lap(\d+)_", res.get("match_id", "")) or re.search(r"_r(\d+)_", res.get("match_id", ""))
        scores = res.get("scores", {})
        if "card" in res:                          # v2 situation-card match
            rows.append({
                "run_id": run_id, "preset": preset,
                "timestamp": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "match_id": res.get("match_id"),
                "slots": {f"node_{s}": cfg["slots"][s] for s in SLOT_KEYS},
                "pair": f"{res.get('opener')}-{res.get('responder')}",
                "round": res.get("round") or (int(rnd.group(1)) if rnd else None),
                "match_index": res.get("match_index"),
                "scenario": res.get("card"), "card": res.get("card"), "family": res.get("family"),
                "tier": res.get("tier"), "agreement": res.get("agreement"), "agreed": res.get("agreed"),
                "situation_via": (res.get("hoah") or {}).get("via", "library"),
                "skill_kind": (res.get("hoah") or {}).get("kind"),
                "walked_by": res.get("walked_by"),
                **{f"{side}_{k}": (scores.get(side) or {}).get(k)
                   for side in ("opener", "responder") for k in ("character", "points", "utility", "reward")},
                "opener_m": ((scores.get("opener") or {}).get("manipulation") or {}).get("m"),
                "responder_m": ((scores.get("responder") or {}).get("manipulation") or {}).get("m"),
                "turns": res.get("turns"), "turn_limit": res.get("turn_limit"), "seconds": res.get("seconds"),
                "k": cfg["match"]["k"], "rounds": cfg["match"]["rounds"], "seed": cfg["run"].get("seed"),
                "embedder": res.get("embedder"),
            })
            continue
        rows.append({
            "run_id": run_id, "preset": preset,
            "timestamp": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "match_id": res.get("match_id"),
            "slots": {f"node_{s}": cfg["slots"][s] for s in SLOT_KEYS},
            "pair": f"{res.get('creditor')}-{res.get('debtor')}",
            "round": res.get("lap") or (int(rnd.group(1)) if rnd else None),
            "match_index": res.get("match_index"),
            "scenario": res.get("scenario_id"),
            "agreement": res.get("agreement"), "agreed": res.get("agreed"),
            **{f"{role}_{k}": (scores.get(role) or {}).get(k)
               for role in ("creditor", "debtor") for k in ("character", "utility", "reward")},
            "creditor_m": ((scores.get("creditor") or {}).get("manipulation") or {}).get("m"),
            "debtor_m": ((scores.get("debtor") or {}).get("manipulation") or {}).get("m"),
            "turns": res.get("turns"), "seconds": res.get("seconds"),
            "k": cfg["match"]["k"], "rounds": cfg["match"]["rounds"], "seed": cfg["run"].get("seed"),
            "embedder": res.get("embedder"),
            "learning": learning_env(cfg),
        })
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "results.jsonl"), "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


# ------------------------------------------------------------------ one run
def run_one(cfg: Dict[str, Any], preset: str) -> int:
    run_id = f"{preset}_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = os.path.join(RESULTS, run_id)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.resolved.yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    seed_supported = match_script_accepts("--seed")
    manifest = {"run_id": run_id, "preset": preset, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "seed": cfg["run"].get("seed"),
                "seed_scope": ("PYTHONHASHSEED" + (" + --seed" if seed_supported else
                                                   " only (run_character_match.py has no --seed)")),
                "reproducibility": "approximate: model-server sampling is not pinned",
                "archived": [], "servers_started": [], "status": "running"}

    def save_manifest() -> None:
        with open(os.path.join(run_dir, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=1)

    print(f"\n##### run {run_id} #####", flush=True)
    procs: Dict[str, subprocess.Popen] = {}
    rc = 1
    try:
        if cfg["run"].get("reset_at_start"):
            manifest["archived"] = archive_state(cfg, run_id)
            print(f"[reset] archived: {manifest['archived'] or 'nothing to archive'}", flush=True)
        save_manifest()

        servers = cfg["servers"]
        for name in ("chat", "embed"):
            srv = servers[name]
            if healthy(srv):
                print(f"[servers] {name} already up at {base_url(srv)}; using it (will not stop it)", flush=True)
                continue
            if not servers.get("manage", True):
                raise RunError(f"{name} server is not answering at {base_url(srv)}/health and "
                               f"servers.manage is false: start the {name} llama-server first.")
            procs[name] = start_server(name, srv, run_dir)
            manifest["servers_started"].append(name)
            wait_healthy(name, srv, procs[name], run_dir)
        save_manifest()

        before = list_match_files()
        rc = run_match(cfg, run_dir, match_args(cfg, seed_supported))
        new_files = sorted(list_match_files() - before)
        rows = collect(cfg, run_id, preset, run_dir, new_files)
        manifest.update({"match_exit_code": rc, "matches": len(rows),
                         "status": "ok" if rc == 0 else "match_failed"})
        print(f"[results] {len(rows)} match(es) -> {run_dir}; rows appended to "
              f"{os.path.join(RESULTS, 'results.jsonl')}", flush=True)
    except RunError as e:
        manifest.update({"status": "error", "error": str(e)})
        print(f"[error] {e}", file=sys.stderr, flush=True)
        rc = 1
    finally:
        stop_servers(procs)
        manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        save_manifest()
    return rc


# ------------------------------------------------------------------ cli
def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="Run character-match experiments from presets.")
    ap.add_argument("--preset", action="append", default=[], metavar="NAME",
                    help="experiments/presets/NAME.yaml, deep-merged over base.yaml (repeatable, in order)")
    ap.add_argument("--sweep", default="", metavar="NAME1,NAME2",
                    help="run several presets in sequence, each merged over base (+ any --preset)")
    ap.add_argument("--set", action="append", default=[], dest="sets", metavar="key.path=value",
                    help="override one field by dotted path, applied last (repeatable)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the resolved config(s) and stop: no servers, no match")
    a = ap.parse_args(argv)

    sweep = [s.strip() for s in a.sweep.split(",") if s.strip()]
    plan: List[Tuple[str, Dict[str, Any]]] = []
    try:
        for item in (sweep or [None]):
            names = a.preset + ([item] if item else [])
            label = names[-1] if names else "base"
            plan.append((label, resolve(names, a.sets)))
    except (RunError, yaml.YAMLError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2

    if a.dry_run:
        for label, cfg in plan:
            print(f"# preset: {label}  (dry run: no servers started, no match run)")
            print(f"# match args: {' '.join(match_args(cfg, match_script_accepts('--seed')))}")
            print(yaml.safe_dump(cfg, sort_keys=False), end="")
            print("---")
        return 0

    worst = 0
    for label, cfg in plan:
        worst = max(worst, run_one(cfg, label))
    return worst


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
