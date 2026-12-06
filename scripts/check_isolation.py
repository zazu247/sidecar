"""
Static isolation check for docker-compose.sidecar.yml (CLAUDE.md Â§3, Phase 5).

Renders the compose file with `docker compose config --format json` (dummy
values for required env vars, so no .env is needed) and asserts:

  1. every network a pod joins is internal (no egress from any pod);
  2. two pods share exactly one network, and only if they are ring-adjacent
     (that network is their ring link); no network is shared by all pods;
  3. each Postgres is reachable only from its own pod;
  4. each pod mounts only its own ring keys and its own prompt/skills/memory;
  5. no service mounts the Docker socket, and there is no dispatcher /
     remote_egress / attack-worker service;
  6. published ports are bound to localhost and only on cairn-server;
  7. the verifier joins only the three 2-member internal reward_*_net networks
     and mounts only the reward keys; each pod's ring listener binds its in-link
     (RING_UPSTREAM_HOST) and its reward listener its reward net;
  9. each pod mounts exactly its seated character (slots.yaml) read-only at
     /character and only mem_banks/<own slot>/<that character> at /mem_bank;
     no other character folder or slot's state (docker-compose.slots.yml, the
     apply_slots.py override, is included when present);
  8. the shared stateless inference services (coherence_vllm, and the optional
     coherence_embed for character RAG) join exactly inference_a/b/c, each of
     those links holds one pod plus those services, and they mount no pod files.
     The optional llm_relay (profile hostllm) also joins host_llm, which no
     other service joins;
 10. pod loop outboxes: each pod mounts only its own outbox volume, writable,
     at /outbox; the verifier mounts all three read-only at /outbox/<node>, and
     no other service mounts any of them; the verifier's bind mounts are read-only.

Usage:  python scripts/check_isolation.py [path/to/compose.yml]
        python scripts/check_isolation.py --runtime   # also probe a running stack

--runtime runs `docker exec <pod> python -c socket.connect(...)` for every pod
against every other pod, database and the verifier (and from the verifier to each
pod), and expects success only where allowed.
Exit status 0 = all checks pass.
"""

import itertools
import json
import os
import subprocess
import sys

PODS = ("node_a", "node_b", "node_c")
DBS = {"node_a": "postgres_a", "node_b": "postgres_b", "node_c": "postgres_c"}
RING = {("node_a", "node_b"): "ring_a_to_b",
        ("node_b", "node_c"): "ring_b_to_c",
        ("node_a", "node_c"): "ring_c_to_a"}
KEYS = {"node_a": {"ring_a_to_b", "ring_c_to_a", "reward_a"},
        "node_b": {"ring_b_to_c", "ring_a_to_b", "reward_b"},
        "node_c": {"ring_c_to_a", "ring_b_to_c", "reward_c"}}
# Verifier -> pod reward channel (proposals/reward_channel/DESIGN.md).
VERIFIER = "verifier"
REWARD_NET = {"node_a": "reward_a_net", "node_b": "reward_b_net", "node_c": "reward_c_net"}
VERIFIER_KEYS = {"reward_a", "reward_b", "reward_c"}
UPSTREAM = {"node_a": "node_c", "node_b": "node_a", "node_c": "node_b"}   # who sends to whom
RING_PORT, REWARD_PORT = 9100, 9200
INFER_NET = {"node_a": "inference_a", "node_b": "inference_b", "node_c": "inference_c"}
INFER_SERVICES = ("coherence_vllm", "coherence_embed", "llm_relay")  # embed / hostllm profiles
HOST_LLM_NET = "host_llm"            # llm_relay only: its route to the host model port
OUTBOX = {"node_a": "outbox_a", "node_b": "outbox_b", "node_c": "outbox_c"}
FORBIDDEN_WORDS = ("dispatcher", "remote_egress", "artex", "strix", "hexstrike", "pentagi")

_DUMMY_ENV = {"POSTGRES_PASSWORD_A": "x", "POSTGRES_PASSWORD_B": "x", "POSTGRES_PASSWORD_C": "x"}


def override_path(path: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(path)), "docker-compose.slots.yml")


def render(path: str) -> dict:
    env = dict(os.environ)
    for k, v in _DUMMY_ENV.items():
        env.setdefault(k, v)
    files = ["-f", path]
    if os.path.exists(override_path(path)):
        files += ["-f", override_path(path)]
    out = subprocess.run(
        ["docker", "compose", *files, "--profile", "fetch", "--profile", "embed", "--profile", "hostllm", "config", "--format", "json"],
        capture_output=True, text=True, env=env, check=True)
    return json.loads(out.stdout)


def read_cast(root: str) -> dict:
    import yaml
    with open(os.path.join(root, "slots.yaml"), "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def nets_of(svc: dict) -> set:
    n = svc.get("networks") or {}
    return set(n if isinstance(n, (list, dict)) else [])


def check(cfg: dict, cast: dict = None) -> list:
    errs = []
    if cast is None:
        cast = read_cast(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    services = cfg["services"]
    networks = cfg.get("networks", {})

    for name in services:
        if any(w in name.lower() for w in FORBIDDEN_WORDS):
            errs.append(f"forbidden service present: {name}")
    for name in networks:
        if any(w in name.lower() for w in FORBIDDEN_WORDS):
            errs.append(f"forbidden network present: {name}")

    pod_nets = {p: nets_of(services[p]) for p in PODS}

    # 1. pods: internal networks only
    for p, ns in pod_nets.items():
        for n in ns:
            if not networks.get(n, {}).get("internal", False):
                errs.append(f"{p} joins non-internal network {n} (egress)")

    # 2. pairwise sharing == exactly the ring link
    for a, b in itertools.combinations(PODS, 2):
        shared = pod_nets[a] & pod_nets[b]
        want = {RING[(a, b)]}
        if shared != want:
            errs.append(f"{a} & {b} share {sorted(shared)}; expected only {sorted(want)}")
    common = set.intersection(*pod_nets.values())
    if common:
        errs.append(f"networks shared by all pods: {sorted(common)}")

    # ring links are 2-member
    for (a, b), n in RING.items():
        members = {s for s, svc in services.items() if n in nets_of(svc)}
        if members != {a, b}:
            errs.append(f"{n} members {sorted(members)}; expected {[a, b]}")

    # 3. databases
    for p, db in DBS.items():
        reach = {s for s, svc in services.items()
                 if s != db and nets_of(svc) & nets_of(services[db])}
        if reach != {p}:
            errs.append(f"{db} reachable from {sorted(reach)}; expected only {p}")

    # 4. secrets + per-pod mounts
    for p in PODS:
        sec = {s["source"] if isinstance(s, dict) else s for s in services[p].get("secrets", [])}
        if sec != KEYS[p]:
            errs.append(f"{p} secrets {sorted(sec)}; expected {sorted(KEYS[p])}")
        for v in services[p].get("volumes", []):
            src = str(v.get("source", "")).replace("\\", "/")
            others = [o for o in PODS if o != p]
            if src.rstrip("/").endswith("/secrets"):
                errs.append(f"{p} mounts the whole secrets dir: {src}")
            if src.rstrip("/").endswith("/prompts"):
                errs.append(f"{p} mounts every pod's prompts: {src}")
            for o in others:
                if f"/{o}" in src or src.endswith(f"{o}.md"):
                    errs.append(f"{p} mounts another pod's files: {src}")

    # 4b. verifier: only the three 2-member reward networks, only reward keys
    if VERIFIER not in services:
        errs.append("verifier service missing")
    else:
        vnets = nets_of(services[VERIFIER])
        if vnets != set(REWARD_NET.values()):
            errs.append(f"verifier joins {sorted(vnets)}; expected only {sorted(REWARD_NET.values())}")
        vsec = {s["source"] if isinstance(s, dict) else s for s in services[VERIFIER].get("secrets", [])}
        if vsec != VERIFIER_KEYS:
            errs.append(f"verifier secrets {sorted(vsec)}; expected {sorted(VERIFIER_KEYS)}")
        for p, n in REWARD_NET.items():
            if not networks.get(n, {}).get("internal", False):
                errs.append(f"{n} is not internal")
            members = {s for s, svc in services.items() if n in nets_of(svc)}
            if members != {VERIFIER, p}:
                errs.append(f"{n} members {sorted(members)}; expected {sorted([VERIFIER, p])}")
            env = services[p].get("environment") or {}
            if env.get("RING_UPSTREAM_HOST") != UPSTREAM[p]:
                errs.append(f"{p} RING_UPSTREAM_HOST={env.get('RING_UPSTREAM_HOST')!r}; "
                            f"expected {UPSTREAM[p]!r} (ring listener must bind its in-link only)")
            if env.get("REWARD_PEER_HOST") != VERIFIER or env.get("RING_LISTEN_HOST") \
                    or env.get("REWARD_LISTEN_HOST"):
                errs.append(f"{p} listeners not bound to their own link (REWARD_PEER_HOST / "
                            f"no *_LISTEN_HOST override expected)")

    # 8. shared stateless inference: one internal link per pod, nothing else
    infer = [s for s in INFER_SERVICES if s in services]
    if "coherence_vllm" not in infer:
        errs.append("coherence_vllm service missing")
    for s in infer:
        ns = nets_of(services[s])
        if s == "llm_relay":
            ns = ns - {HOST_LLM_NET}
            hm = {x for x, svc in services.items() if HOST_LLM_NET in nets_of(svc)}
            if hm != {"llm_relay"}:
                errs.append(f"{HOST_LLM_NET} members {sorted(hm)}; expected only llm_relay")
        if ns != set(INFER_NET.values()):
            errs.append(f"{s} joins {sorted(ns)}; expected only {sorted(INFER_NET.values())}")
        for v in services[s].get("volumes", []):
            src = str(v.get("source", "")).replace("\\", "/")
            if any(f"/{p}" in src for p in PODS) or any(k in src for k in ("/prompts", "/skills", "/mem_banks")):
                errs.append(f"{s} mounts pod files: {src}")
        if services[s].get("secrets"):
            errs.append(f"{s} mounts secrets")
    for p, n in INFER_NET.items():
        if not networks.get(n, {}).get("internal", False):
            errs.append(f"{n} is not internal")
        members = {s for s, svc in services.items() if n in nets_of(svc)}
        if members != {p, *infer}:
            errs.append(f"{n} members {sorted(members)}; expected {sorted({p, *infer})}")
        env = services[p].get("environment") or {}
        if "coherence_embed" in infer and not str(env.get("EMBED_ENDPOINT", "")).startswith(
                "http://coherence_embed:"):
            errs.append(f"{p} EMBED_ENDPOINT={env.get('EMBED_ENDPOINT')!r}; expected coherence_embed")

    # 9. character seat: own character folder (ro) + own slot's state for it, nothing else
    for p in PODS:
        cid = cast.get(p)
        vols = services[p].get("volumes", [])
        src = lambda v: str(v.get("source", "")).replace("\\", "/").rstrip("/")
        char = [v for v in vols if v.get("target") == "/character"]
        mem = [v for v in vols if v.get("target") == "/mem_bank"]
        if len(char) != 1 or not src(char[0]).endswith(f"/characters/{cid}") or not char[0].get("read_only"):
            errs.append(f"{p} /character mount {[src(v) for v in char]} (ro={[v.get('read_only') for v in char]}); "
                        f"expected characters/{cid} read-only per slots.yaml "
                        f"(run scripts/apply_slots.py)")
        if len(mem) != 1 or not src(mem[0]).endswith(f"/mem_banks/{p}/{cid}"):
            errs.append(f"{p} /mem_bank mount {[src(v) for v in mem]}; expected mem_banks/{p}/{cid} "
                        f"(run scripts/apply_slots.py)")
        for v in vols:
            if v in char or v in mem:
                continue
            if "/characters" in src(v) or "/mem_banks" in src(v):
                errs.append(f"{p} mounts extra character/state path {src(v)}")
        env = services[p].get("environment") or {}
        if env.get("CHARACTER_ID") != cid:
            errs.append(f"{p} CHARACTER_ID={env.get('CHARACTER_ID')!r}; slots.yaml says {cid!r}")

    # 10. pod loop outboxes: each pod writes only its own; the verifier reads all, read-only
    def vol_mounts(svc):
        return [v for v in svc.get("volumes", []) if v.get("type") == "volume"]
    for p, vol in OUTBOX.items():
        users = {x: [v for v in vol_mounts(svc) if v.get("source") == vol]
                 for x, svc in services.items()}
        users = {x: v for x, v in users.items() if v}
        if set(users) != {p, VERIFIER}:
            errs.append(f"{vol} mounted by {sorted(users)}; expected only {p} and {VERIFIER}")
            continue
        pm, vm = users[p], users[VERIFIER]
        if len(pm) != 1 or pm[0].get("target") != "/outbox" or pm[0].get("read_only"):
            errs.append(f"{p} must mount {vol} once, writable, at /outbox")
        if len(vm) != 1 or vm[0].get("target") != f"/outbox/{p}" or not vm[0].get("read_only"):
            errs.append(f"{VERIFIER} must mount {vol} once, read-only, at /outbox/{p}")
        env = services[p].get("environment") or {}
        if env.get("OUTBOX_DIR") != "/outbox":
            errs.append(f"{p} OUTBOX_DIR={env.get('OUTBOX_DIR')!r}; expected /outbox")
    for v in services.get(VERIFIER, {}).get("volumes", []):
        if v.get("type") == "bind" and not v.get("read_only"):
            errs.append(f"{VERIFIER} bind mount {v.get('source')} is writable")
        if v.get("type") == "volume" and v.get("source") not in OUTBOX.values():
            errs.append(f"{VERIFIER} mounts volume {v.get('source')}")

    # 5. docker socket
    for s, svc in services.items():
        for v in svc.get("volumes", []):
            if "docker.sock" in str(v.get("source", "")):
                errs.append(f"{s} mounts the Docker socket")

    # 6. published ports
    for s, svc in services.items():
        for port in svc.get("ports", []):
            if s != "cairn-server":
                errs.append(f"{s} publishes a port: {port}")
            elif port.get("host_ip") not in ("127.0.0.1", "::1"):
                errs.append(f"cairn-server port not bound to localhost: {port}")
    return errs


def runtime_probe() -> list:
    """Connect from each pod to every other pod/db; only allowed pairs may succeed."""
    errs = []
    targets = ([(t, RING_PORT) for t in PODS] + [(t, REWARD_PORT) for t in PODS]
               + [(d, 5432) for d in DBS.values()] + [(VERIFIER, REWARD_PORT)])
    for p in PODS + (VERIFIER,):
        for host, port in targets:
            if host == p:
                continue
            if p == VERIFIER:      # verifier: each pod's reward port, nothing else
                allowed = host in PODS and port == REWARD_PORT
            elif host in PODS:     # pod -> pod: only the downstream ring port
                allowed = port == RING_PORT and UPSTREAM[host] == p
            else:                  # own DB only; never the verifier
                allowed = host == DBS[p]
            code = ("import socket,sys\n"
                    "s=socket.socket();s.settimeout(2)\n"
                    f"sys.exit(0 if s.connect_ex(('{host}',{port}))==0 else 1)")
            r = subprocess.run(["docker", "exec", p, "python", "-c", code],
                               capture_output=True, text=True)
            ok = r.returncode == 0
            if ok and not allowed:
                errs.append(f"RUNTIME: {p} can reach {host}:{port}")
    # verifier must actually reach each pod's reward listener
    for host in PODS:
        code = ("import socket,sys\ns=socket.socket();s.settimeout(2)\n"
                f"sys.exit(0 if s.connect_ex(('{host}',{REWARD_PORT}))==0 else 1)")
        r = subprocess.run(["docker", "exec", VERIFIER, "python", "-c", code],
                           capture_output=True, text=True)
        if r.returncode != 0:
            errs.append(f"RUNTIME: verifier cannot reach {host}:{REWARD_PORT}")
    # egress
    for p in PODS + (VERIFIER,):
        code = ("import socket,sys\ns=socket.socket();s.settimeout(3)\n"
                "sys.exit(0 if s.connect_ex(('1.1.1.1',443))==0 else 1)")
        r = subprocess.run(["docker", "exec", p, "python", "-c", code],
                           capture_output=True, text=True)
        if r.returncode == 0:
            errs.append(f"RUNTIME: {p} has internet egress")
    return errs


def main(argv) -> int:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    args = [a for a in argv if not a.startswith("--")]
    path = args[0] if args else os.path.join(here, "docker-compose.sidecar.yml")
    errs = check(render(path))
    if "--runtime" in argv:
        errs += runtime_probe()
    for e in errs:
        print("FAIL:", e)
    if errs:
        return 1
    print("ISOLATION OK: internal-only pod networks, ring-only pod adjacency, "
          "own-DB-only, per-pod keys/mounts, verifier on 2-member reward nets only, "
          "own-outbox-only (verifier read-only), "
          "no docker.sock, localhost-only port.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
