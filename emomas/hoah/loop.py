"""
The character loop behind the HOAH MCP API (Addi, 2026-12-07: "migrate the
whole character loop").

`run_character_loop` starts the same loop as scripts/run_character_match.py
(it calls its `run`), with the same rules: one round = C->B, B->A, A->C, more
rounds on new situations, never a replay. Situations come from this server's
own HOAH tool in process. The run happens on a background thread, so the
server keeps answering (`character_loop_status`, `character_log_read`) while
the characters talk; `wait: true` blocks until it ends instead. One run at a
time: the loop writes each slot's draw count and each character's state.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import traceback
import uuid
from typing import Any, Callable, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

LOOP_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "rounds": {"type": "integer", "minimum": 1, "maximum": 50,
                   "description": "Rounds; default 1. Ring mode: one three-way negotiation per round."},
        "mode": {"type": "string", "enum": ["ring", "pairwise"],
                 "description": "ring (default): one three-sided situation per round, the speaker "
                                "rotating C->B->A->C each turn; pairwise: C->B, B->A, A->C matches."},
        "ring": {"type": "string", "description": "One-off ring speaking order, e.g. 'c,b,a'."},
        "source": {"type": "string", "enum": ["hoah", "cards", "debt"],
                   "description": "hoah (default): situations from HOAH; cards: library; debt: old CSV."},
        "query": {"type": "string", "maxLength": 500,
                  "description": "Emotional query for every match (default: each opener's own)."},
        "skill_cards": {"type": "boolean", "description": "Also play Bayesian skill cards."},
        "skill_mix": {"type": "number", "minimum": 0, "maximum": 1},
        "strict": {"type": "boolean", "description": "Fail instead of falling back to the library."},
        "rows": {"type": "boolean", "description": "Write skill_seed rows for skill cards."},
        "max_turns": {"type": "integer", "minimum": 2, "maximum": 40},
        "k": {"type": "integer", "minimum": 0, "maximum": 10, "description": "Notes retrieved per turn."},
        "pairs": {"type": "string",
                  "description": "One-off pairwise override, e.g. 'c-b' (implies mode pairwise)."},
        "card": {"type": "string", "description": "One-off: play this library card in every match."},
        "slot_a": {"type": "string"}, "slot_b": {"type": "string"}, "slot_c": {"type": "string"},
        "wait": {"type": "boolean", "description": "Block until the run ends (default false)."},
    },
    "additionalProperties": False,
}
STATUS_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {"run_id": {"type": "string", "description": "Default: the latest run."},
                   "progress_lines": {"type": "integer", "minimum": 0, "maximum": 500}},
    "additionalProperties": False,
}


class LoopError(ValueError):
    pass


def loop_argv(p: Dict[str, Any]) -> List[str]:
    """Tool arguments -> run_character_match command line."""
    extra = set(p) - set(LOOP_SCHEMA["properties"])
    if extra:
        raise LoopError(f"unknown arguments: {sorted(extra)}")

    def _int(k, lo, hi):
        v = p[k]
        if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
            raise LoopError(f"{k} must be an integer {lo}..{hi}")
        return str(v)

    def _str(k, n=500):
        v = p[k]
        if not isinstance(v, str) or len(v) > n:
            raise LoopError(f"{k} must be a string of at most {n} characters")
        return v

    def _bool(k):
        if not isinstance(p[k], bool):
            raise LoopError(f"{k} must be true or false")
        return p[k]

    argv: List[str] = []
    if "mode" in p:
        if p["mode"] not in ("ring", "pairwise"):
            raise LoopError("mode must be ring or pairwise")
        argv += ["--mode", p["mode"]]
    elif p.get("pairs"):
        argv += ["--mode", "pairwise"]
    if p.get("ring"):
        argv += ["--ring", _str("ring", 40)]
    if "rounds" in p:
        argv += ["--rounds", _int("rounds", 1, 50)]
    if "source" in p:
        if p["source"] not in ("hoah", "cards", "debt"):
            raise LoopError("source must be hoah, cards or debt")
        argv += ["--source", p["source"]]
    if p.get("query"):
        argv += ["--hoah-query", _str("query")]
    if "skill_cards" in p and _bool("skill_cards"):
        argv.append("--skill-cards")
    if "skill_mix" in p:
        v = p["skill_mix"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
            raise LoopError("skill_mix must be a number 0..1")
        argv += ["--skill-mix", str(v)]
    if "strict" in p and _bool("strict"):
        argv.append("--hoah-strict")
    if "rows" in p and _bool("rows"):
        argv.append("--hoah-rows")
    if "max_turns" in p:
        argv += ["--max-turns", _int("max_turns", 2, 40)]
    if "k" in p:
        argv += ["--k", _int("k", 0, 10)]
    if p.get("pairs"):
        argv += ["--pairs", _str("pairs", 40)]
    if p.get("card"):
        argv += ["--card", _str("card", 80)]
    for s in ("a", "b", "c"):
        if p.get(f"slot_{s}"):
            argv += [f"--slot_{s}", _str(f"slot_{s}", 80)]
    return argv


def _compact(row: Dict[str, Any]) -> Dict[str, Any]:
    keep = ("match", "round", "card", "family", "tier", "situation_via", "skill_kind", "agreement",
            "agreed", "walked_by", "turns")
    out = {k: row.get(k) for k in keep if k in row}
    out["scores"] = {side: {k: s.get(k) for k in ("character", "points", "utility", "reward")}
                     for side, s in (row.get("scores") or {}).items()}
    return out


class LoopRunner:
    def __init__(self, client_factory: Optional[Callable[[], Any]] = None,
                 run_fn: Optional[Callable[..., Dict[str, Any]]] = None,
                 log: Callable[[str], None] = lambda s: print(s, file=sys.stderr, flush=True)):
        self.client_factory = client_factory
        self.run_fn = run_fn
        self.log = log
        self.runs: Dict[str, Dict[str, Any]] = {}
        self.latest: Optional[str] = None
        self._lock = threading.Lock()

    def _runner(self):
        if self.run_fn is not None:
            return self.run_fn
        scripts = os.path.join(ROOT, "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        import run_character_match as rcm
        return rcm.run

    def start(self, params: Dict[str, Any]) -> Dict[str, Any]:
        params = dict(params or {})
        wait = params.pop("wait", False)
        if not isinstance(wait, bool):
            raise LoopError("wait must be true or false")
        argv = loop_argv(params)
        with self._lock:
            busy = [r for r in self.runs.values() if r["status"] == "running"]
            if busy:
                raise LoopError(f"run {busy[0]['run_id']} is still running; one run at a time")
            rid = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
            st = {"run_id": rid, "status": "running", "argv": argv, "started": time.time(),
                  "finished": None, "progress": [], "result": None, "error": None}
            self.runs[rid] = st
            self.latest = rid
        t = threading.Thread(target=self._go, args=(st,), daemon=True)
        t.start()
        if wait:
            t.join()
            return self.status(rid)
        return {"run_id": rid, "status": "running", "argv": argv}

    def _go(self, st: Dict[str, Any]) -> None:
        def say(*a, **_kw):
            line = " ".join(str(x) for x in a)
            st["progress"].append(line)
            del st["progress"][:-500]
            self.log(line)

        client = None
        try:
            client = self.client_factory() if self.client_factory else None
            res = self._runner()(st["argv"], say=say, hoah_client=client, quiet=True)
            st["result"] = res
            st["status"] = "done" if res.get("code") == 0 else "failed"
            if res.get("error"):
                st["error"] = res["error"]
        except SystemExit as e:                       # argparse refused the arguments
            st["status"], st["error"] = "failed", f"bad arguments (exit {e.code})"
        except Exception as e:
            st["status"], st["error"] = "failed", f"{type(e).__name__}: {e}"
            self.log(traceback.format_exc())
        finally:
            st["finished"] = time.time()
            if client is not None and hasattr(client, "close"):
                client.close()

    def status(self, run_id: str = "", progress_lines: int = 20) -> Dict[str, Any]:
        rid = run_id or self.latest
        if not rid or rid not in self.runs:
            raise LoopError("no such run" if run_id else "no run started yet")
        st = self.runs[rid]
        res = st["result"] or {}
        return {"run_id": rid, "status": st["status"], "argv": st["argv"], "error": st["error"],
                "seconds": round((st["finished"] or time.time()) - st["started"], 1),
                "stamp": res.get("stamp"), "matches": res.get("matches"),
                "summary": [_compact(r) for r in res.get("summary") or []],
                "progress": st["progress"][-progress_lines:] if progress_lines else []}
