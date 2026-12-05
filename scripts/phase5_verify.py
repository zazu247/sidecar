"""
Phase 5 verification suite (CLAUDE.md §7).

  python scripts/phase5_verify.py              # everything that can run here
  python scripts/phase5_verify.py --no-runtime # skip the docker network proof
  python scripts/phase5_verify.py --compose other.yml   # check another compose file

Checks
  1. isolation (static)   docker-compose.sidecar.yml topology (scripts/check_isolation.py)
  2. isolation (runtime)  brings the REAL network topology up with tiny stand-in
                          containers (python:3.11-slim listening on each service's
                          port) and proves, by actual TCP connects, that every
                          allowed path works and every other path — cross-pod,
                          cross-DB, internet egress — does not. Pod stand-ins bind
                          like the real pods (emomas/reward_channel.bind_address):
                          ring port on the upstream in-link only, reward port on
                          the pod's reward net only; the verifier listens on
                          nothing. So verifier->own pod :9200 is open and
                          verifier->pod :9100, pod->other pod :9200 and
                          pod->verifier are closed. Stand-ins are used
                          because the real images (vLLM, pod) need a GPU / a build;
                          the networks, names and memberships are the real ones.
  3. utility signs        verifier scoring == dataset utility == Q-learning reward
                          direction, on a grid and on every seeded benchmark row
  4. Q-table coverage     all 392 <e_c, e_d, phase, gap> states are produced by both
                          RL agents' state functions and are learnable
  5. LLM smoke test       SKIPPED unless --llm (needs a model endpoint / API key)

Exit 0 only if every non-skipped check passes.
"""

import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPOSE = os.path.join(ROOT, "docker-compose.sidecar.yml")   # --compose PATH overrides
EMOMAS = os.path.join(ROOT, "emomas")
sys.path[:0] = [EMOMAS, ROOT, os.path.join(ROOT, "scripts")]

PODS = ("node_a", "node_b", "node_c")
DB = {"node_a": "postgres_a", "node_b": "postgres_b", "node_c": "postgres_c"}
UPSTREAM = {"node_a": "node_c", "node_b": "node_a", "node_c": "node_b"}   # ring: A->B->C->A
SHARED = ("coherence_vllm", "coherence_embed", "cairn-server")
INFER = ("coherence_vllm", "coherence_embed")   # stateless; share the inference_* links
VERIFIER = "verifier"
RING_PORT, REWARD_PORT = 9100, 9200
# Ports each stand-in listens on, and the peer whose shared network the listener
# binds to (None = 0.0.0.0). Pods bind like the real code: the ring port on the
# link from their upstream peer, the reward port on their reward net. The
# verifier listens on nothing (the reward channel is push-only).
LISTEN = {**{p: [(RING_PORT, UPSTREAM[p]), (REWARD_PORT, VERIFIER)] for p in PODS},
          **{d: [(5432, None)] for d in DB.values()},
          "coherence_vllm": [(8000, None)], "coherence_embed": [(8080, None)], "cairn-server": [(8000, None)], VERIFIER: []}
# Ports probed on each destination (the verifier: the pod ports, all must be closed).
PROBE_PORTS = {**{s: [p for p, _ in v] for s, v in LISTEN.items()},
               VERIFIER: [RING_PORT, REWARD_PORT]}
PROJECT = "emomas_phase5"

results = []


def record(name, status, detail=""):
    results.append((name, status, detail))
    print(f"[{status:7}] {name}{(' - ' + detail) if detail else ''}", flush=True)


# ---------------------------------------------------------------- 1. static
def check_static():
    import check_isolation as ci
    errs = ci.check(ci.render(COMPOSE))
    for e in errs:
        print("   FAIL:", e)
    record("isolation (static compose topology)", "PASS" if not errs else "FAIL",
           f"{len(errs)} violations")
    return ci


# ---------------------------------------------------------------- 2. runtime
def allowed(src, dst, port):
    """The policy, stated independently of the compose file (CLAUDE.md §3 and
    proposals/reward_channel/DESIGN.md)."""
    if dst == VERIFIER:
        return False                                   # verifier accepts nothing
    if src == VERIFIER:
        return dst in PODS and port == REWARD_PORT     # each pod's reward port only
    if dst in PODS:
        # a pod's ring port only from its upstream neighbour; its reward port
        # only from the verifier (handled above)
        return port == RING_PORT and src == UPSTREAM[dst]
    if src in PODS:
        return dst == DB[src] or dst in SHARED         # own DB, shared services
    if src in INFER and dst in INFER:
        return True     # the two stateless inference services sit on the same
                        # inference_* links; neither holds pod state
    return False                                       # DB<->DB, DB<->shared, ...


# The stand-in binds with the REAL helper (emomas/reward_channel.py, mounted
# read-only), so this proves the pods' actual bind logic on the real networks.
_LISTEN = ("import socket,sys,threading,time\n"
           "sys.path.insert(0,'/rc')\n"
           "from reward_channel import bind_address\n"
           "def srv(p,peer):\n"
           "    s=socket.socket();s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)\n"
           "    s.bind((bind_address(peer,attempts=60,delay_s=0.5) if peer else '0.0.0.0',p))\n"
           "    s.listen(64)\n"
           "    while True:\n"
           "        c,_=s.accept();c.close()\n"
           "for p,peer in SPEC:\n"
           "    threading.Thread(target=srv,args=(p,peer),daemon=True).start()\n"
           "time.sleep(10**9)\n")

_PROBE = ("import socket,sys\n"
          "try:\n"
          "    s=socket.create_connection(('{host}',{port}),timeout={t});s.close();print('OPEN')\n"
          "except Exception as e:\n"
          "    print('CLOSED',type(e).__name__)\n")


def standin_compose(cfg):
    rc = {"type": "bind", "source": os.path.join(EMOMAS, "reward_channel.py"),
          "target": "/rc/reward_channel.py", "read_only": True}
    svcs = {}
    for name, spec in LISTEN.items():
        nets = sorted((cfg["services"][name].get("networks") or {}))
        svcs[name] = {"image": "python:3.11-slim", "pull_policy": "never",
                      "command": ["python", "-c", _LISTEN.replace("SPEC", repr(spec))],
                      "volumes": [rc], "networks": nets, "init": True}
    nets = {n: {"internal": bool(v.get("internal", False))}
            for n, v in cfg["networks"].items() if n != "fetch_egress"}
    return {"name": PROJECT, "services": svcs, "networks": nets}


def dexec(container, code):
    r = subprocess.run(["docker", "exec", container, "python", "-c", code],
                       capture_output=True, text=True, timeout=60)
    return (r.stdout or "").strip()


def _wait_ready(ids, timeout_s=40):
    """Listeners bind only once their peer resolves; wait for the allowed paths."""
    want = [(UPSTREAM[p], p, RING_PORT) for p in PODS] + [(VERIFIER, p, REWARD_PORT) for p in PODS]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if all(dexec(ids[s], _PROBE.format(host=d, port=port, t=2)).startswith("OPEN")
               for s, d, port in want):
            return
        time.sleep(1)


def check_runtime(ci):
    cfg = ci.render(COMPOSE)
    spec = standin_compose(cfg)
    path = os.path.join(tempfile.gettempdir(), "emomas_phase5_compose.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(spec, fh)
    up = ["docker", "compose", "-p", PROJECT, "-f", path]
    try:
        r = subprocess.run(up + ["up", "-d"], capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            record("isolation (runtime network proof)", "FAIL", r.stderr.strip()[-300:])
            return
        ids = {}
        for name in LISTEN:
            out = subprocess.run(up + ["ps", "-q", name], capture_output=True, text=True).stdout
            ids[name] = out.strip()
        _wait_ready(ids)
        bad, ok_allowed, ok_blocked = [], 0, 0
        reward_open, ring_closed_from_verifier = 0, 0
        for src, dst in itertools.permutations(LISTEN, 2):
            for port in PROBE_PORTS[dst]:
                out = dexec(ids[src], _PROBE.format(host=dst, port=port, t=3))
                is_open = out.startswith("OPEN")
                want = allowed(src, dst, port)
                if is_open != want:
                    bad.append(f"{src} -> {dst}:{port} is {'OPEN' if is_open else 'CLOSED'}, "
                               f"policy says {'allowed' if want else 'blocked'} ({out})")
                elif want:
                    ok_allowed += 1
                    reward_open += src == VERIFIER
                else:
                    ok_blocked += 1
                    ring_closed_from_verifier += src == VERIFIER and port == RING_PORT
        egress = []
        for src in PODS + tuple(DB.values()) + INFER + (VERIFIER,):
            for host, port in (("1.1.1.1", 443), ("8.8.8.8", 53)):
                out = dexec(ids[src], _PROBE.format(host=host, port=port, t=3))
                if out.startswith("OPEN"):
                    egress.append(f"{src} -> {host}:{port}")
        for b in bad + [f"egress: {e}" for e in egress]:
            print("   FAIL:", b)
        record("isolation (runtime network proof)", "PASS" if not bad and not egress else "FAIL",
               f"{ok_allowed} allowed paths open, {ok_blocked} forbidden paths closed, "
               f"{len(bad)} mismatches; verifier->pod reward port open {reward_open}/3, "
               f"verifier->pod ring port closed {ring_closed_from_verifier}/3; internet egress "
               f"from pods/DBs/inference/verifier: {'none' if not egress else len(egress)}")
    finally:
        subprocess.run(up + ["down", "-t", "1", "--remove-orphans"], capture_output=True, text=True)


# ---------------------------------------------------------------- 3. utility signs
def check_utility_signs():
    from dataset.utility import compute_utility as ds_u
    from dataset import MAPPINGS
    from verifier.scoring import compute_utility as vf_u
    from verifier import Objective, Outcome, ObjectiveVerifier
    from models import q_state
    errs = []
    grid = [0.5, 1, 7, 30, 150, 480]
    for d in ("lower_is_better", "higher_is_better"):
        for t in grid:
            for a in [t * f for f in (0.25, 0.9, 1.0, 1.1, 3.0)]:
                u1, u2 = ds_u(t, a, d), vf_u(t, a, d)
                if not math.isclose(u1, u2, abs_tol=1e-12):
                    errs.append(f"dataset {u1} != verifier {u2} ({t},{a},{d})")
                better = a < t if d == "lower_is_better" else a > t
                worse = a > t if d == "lower_is_better" else a < t
                if (better and u1 <= 0) or (worse and u1 >= 0) or (a == t and u1 != 0):
                    errs.append(f"sign wrong: O({t},{a},{d})={u1}")
                r = q_state.terminal_reward(True, t, a, d)
                if (better and r <= 1) or (worse and r >= 1):
                    errs.append(f"Q reward disagrees with O_i sign ({t},{a},{d}) -> {r}")
    # the verifier's reward follows the same sign, and manipulation only discounts
    for d, good, bad in (("lower_is_better", 80.0, 120.0), ("higher_is_better", 120.0, 80.0)):
        v = ObjectiveVerifier(dispatch={n: (lambda c: None) for n in PODS})
        for i, a in enumerate((good, bad)):
            v.add_objective(Objective(f"o{i}", "node_a", "anchoring", "debt", i, 100.0, d))
        rw = []
        for i, a in enumerate((good, bad)):
            v.pull("node_a")
            rw.append(v.complete("node_a", Outcome(f"o{i}", "node_a", True, a, 0.0)).reward)
        if not (rw[0] > 0 > rw[1]):
            errs.append(f"verifier reward sign wrong for {d}: {rw}")
    # every benchmark row: a slightly better agreement scores positive
    from dataset import apply_schema, UnifiedDatasetLoader, seed_all
    import sqlite3
    conn = sqlite3.connect(":memory:")
    apply_schema(conn)
    ld = UnifiedDatasetLoader(conn)
    seed_all(ld)
    cur = conn.cursor()
    cur.execute("SELECT dataset_id, target_value, utility_direction FROM emomas_master_dataset")
    rows = cur.fetchall()
    for ds, t, d in rows:
        if d != MAPPINGS[ds]["utility_direction"]:
            errs.append(f"{ds}: row direction {d} != mapping")
        if not t or t <= 0:
            errs.append(f"{ds}: non-positive target {t} (would flip O_i)")
            continue
        better = t * (0.9 if d == "lower_is_better" else 1.1)
        if not (ds_u(t, better, d) > 0 and vf_u(t, better, d) > 0):
            errs.append(f"{ds}: better outcome not positive for T={t}")
    for e in errs[:10]:
        print("   FAIL:", e)
    record("utility-sign alignment (verifier = dataset = Q reward)", "PASS" if not errs else "FAIL",
           f"grid {2 * len(grid) * 5} cases, verifier rewards, {len(rows)} seeded rows; "
           f"{len(errs)} errors")


# ---------------------------------------------------------------- 4. 392 coverage
def check_q_coverage():
    from models import selftest_core  # noqa: F401  (registers langgraph stand-ins if absent)
    from models import q_state as qs
    from models.bayesian_multiagent import OnlineRLTransitionModel, TransitionContext
    from models.rl_agents import QLearningEmotionModel
    want = set(qs.all_state_keys())
    rl = OnlineRLTransitionModel(seed=0)
    got_rl = set()
    for c, d, p, g in itertools.product(qs.EMOTIONS, qs.EMOTIONS, qs.PHASES, (False, True)):
        ctx = TransitionContext(c, d, p, 1, [], 0, 0.5, 0.0, gap_large=g)
        got_rl.add(rl.get_state_key(ctx))
    rounds = {"early": 1, "middle": 5, "late": 10, "crisis": 10}
    got_ql = set()
    for c, d, p, g in itertools.product(qs.EMOTIONS, qs.EMOTIONS, qs.PHASES, (False, True)):
        m = QLearningEmotionModel(seed=0)
        names = {v: k for k, v in qs.NAME_TO_CODE.items()}
        got_ql.add(m._get_state_key({"round": rounds[p], "crisis_indicator": p == "crisis",
                                     "debtor_emotion": d, "current_emotion": names.get(c, c),
                                     "gap_large": g}))
    table = qs.TabularQ(seed=0)
    for k in want:
        table.learn_episode([(k, "N")], 1.0)
    learnable = all(len(table.q[k]) == 7 and table.visits[k] == 1 for k in want)
    ok = got_rl == want and got_ql == want and len(want) == 392 and learnable
    record("392-state Q-table coverage", "PASS" if ok else "FAIL",
           f"EmoMAS RL agent {len(got_rl)}/392, Q-learning baseline {len(got_ql)}/392, "
           f"all states updatable: {learnable}")


# ---------------------------------------------------------------- 5. LLM smoke
def check_llm(enabled):
    if not enabled:
        record("EmoMAS 1-scenario LLM smoke test", "SKIPPED",
               "no model endpoint / API key on this machine; run with --llm where "
               "coherence_vllm or an API key is available")
        return
    cmd = [sys.executable, "experiments/run_all_datasets.py", "--model_type", "bayesian",
           "--dataset_type", "debt", "--scenarios", "1", "--iterations", "1", "--max_dialog_len", "4"]
    if os.environ.get("VLLM_ENDPOINT"):
        cmd += ["--model_creditor", "vllm", "--model_debtor", "vllm"]
    # The runner prints emoji: decode as UTF-8, not the Windows console codepage.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run(cmd, cwd=EMOMAS, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, timeout=1800)
    out = r.stdout or ""
    if r.returncode == 0:
        rate = [l.strip() for l in out.splitlines() if "Success Rate:" in l]
        detail = (f"ran via {os.environ['VLLM_ENDPOINT']}; " if os.environ.get("VLLM_ENDPOINT") else "") + \
                 (rate[-1] if rate else out.strip()[-200:])
    else:
        detail = (r.stderr or out).strip()[-200:]
    record("EmoMAS 1-scenario LLM smoke test", "PASS" if r.returncode == 0 else "FAIL", detail)


def main(argv):
    global COMPOSE
    if "--compose" in argv:
        COMPOSE = os.path.abspath(argv[argv.index("--compose") + 1])
    ci = check_static()
    if "--no-runtime" in argv:
        record("isolation (runtime network proof)", "SKIPPED", "--no-runtime")
    else:
        check_runtime(ci)
    check_utility_signs()
    check_q_coverage()
    check_llm("--llm" in argv)
    failed = [r for r in results if r[1] == "FAIL"]
    print(f"\nPHASE 5: {sum(r[1] == 'PASS' for r in results)} passed, {len(failed)} failed, "
          f"{sum(r[1] == 'SKIPPED' for r in results)} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
