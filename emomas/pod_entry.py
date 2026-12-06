"""
Phase-2 pod entrypoint (seam check + heartbeat).

This is NOT the ring daemon — that lands in Phase 3. Its job is to prove the
Phase-2 seams wire together inside the container:
  - the character prompt mounts and loads,
  - the local vLLM client constructs and the endpoint is reachable,
  - the dual CPU encoders are importable.
Then it idles with a heartbeat so the container stays inspectable.

Run locally (no container) just to smoke-test imports:
    python -I pod_entry.py --check-only

Dataset (CLAUDE.md §6): when PG_DSN is set, the pod opens its OWN Postgres,
applies the emomas_master_dataset schema, and with --seed (or SEED_DATASET=1)
seeds the 4 benchmarks if its table is empty. `reward_sink()` harvests only from
this node's dataset and only once per objective. In process it is this node's
entry in the verifier's dispatch map; in the container, `start_reward_listener`
serves it over the pod's own reward network (reward_channel.py).

Pod loop (proposals/pod_loop/DESIGN.md): with OUTBOX_DIR set, the same listener
also takes pushed objectives; pod_loop.PodLoop negotiates each one locally and
leaves the outcome in /outbox for the verifier to read.
"""

import os
import sys
import time
import json
import urllib.request

# Isolated mode (-I) drops the script's own directory from sys.path; re-add it
# so the in-tree `llm` package imports whether launched as `python -I pod_entry.py`
# or `python -m`.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _banner(node_id: str) -> None:
    print(f"=== EmoMAS pod [{node_id}] — Phase-2 seam check ===", flush=True)


def load_character_prompt() -> str:
    """The character seated in this slot (characters/<id>, mounted at CHARACTER_DIR),
    validated and rendered for this slot. Falls back to a plain CHARACTER_PROMPT file."""
    if os.environ.get("CHARACTER_DIR"):
        try:
            from character.character import Character
            ch = Character.from_env()
            text = ch.prompt
            print(f"[prompt] {ch.character_id} v{ch.version} ({ch.spec['status']}) in "
                  f"{ch.node_id}: {len(text)} chars; state {ch.mem_bank}", flush=True)
            return text
        except Exception as e:
            print(f"[prompt] ERROR: character in {os.environ['CHARACTER_DIR']!r} not loadable: {e}",
                  flush=True)
            return ""
    path = os.environ.get("CHARACTER_PROMPT", "")
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        print(f"[prompt] loaded {len(text)} chars from {path}", flush=True)
        return text
    print(f"[prompt] WARNING: CHARACTER_PROMPT not found: {path!r}", flush=True)
    return ""


def check_vllm() -> bool:
    endpoint = os.environ.get("VLLM_ENDPOINT", "http://coherence_vllm:8000/v1")
    # Construct the client (lazy OpenAI import); non-fatal if openai missing.
    try:
        from llm.vllm_client import VLLMCoherenceClient, EMOTIONS, PHASES
        VLLMCoherenceClient()  # construct only
        print(f"[vllm] client constructed for {endpoint} "
              f"(7 emotions x {len(PHASES)} phases = {len(EMOTIONS)*len(PHASES)} cells)",
              flush=True)
    except Exception as e:
        print(f"[vllm] client construct failed (ok in check-only): {e}", flush=True)
    # Best-effort reachability ping to the OpenAI /models route.
    url = endpoint.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            ok = r.status == 200
            print(f"[vllm] {url} -> {r.status}", flush=True)
            return ok
    except Exception as e:
        print(f"[vllm] {url} unreachable (expected until coherence_vllm is up): {e}",
              flush=True)
        return False


def check_encoders() -> None:
    try:
        import transformers  # noqa: F401
        print("[encoders] transformers importable (affect encoder available)", flush=True)
    except Exception as e:
        print(f"[encoders] transformers missing: {e}", flush=True)
    try:
        import sentence_transformers  # noqa: F401
        print("[encoders] sentence-transformers importable (semantic encoder available)",
              flush=True)
    except Exception as e:
        print(f"[encoders] sentence-transformers missing: {e}", flush=True)


def open_dataset(node_id: str, seed: bool = False, dsn: str = None):
    """This pod's own emomas_master_dataset (PG_DSN), schema applied; optionally
    seeded from the 4 benchmark CSVs when empty. Returns a loader, or None when
    no DSN is configured (check-only / local runs)."""
    dsn = dsn or os.environ.get("PG_DSN", "")
    if not dsn:
        print(f"[dataset] PG_DSN not set; dataset disabled", flush=True)
        return None
    import psycopg
    from dataset import apply_schema, UnifiedDatasetLoader, seed_all
    conn = psycopg.connect(dsn)
    apply_schema(conn, backend="postgres")
    loader = UnifiedDatasetLoader(conn, paramstyle="format")
    n = loader.count()
    if seed and n == 0:
        stats: dict = {}
        counts = seed_all(loader, seed=int(os.environ.get("SEED_RNG", "0")), stats=stats)
        print(f"[dataset] {node_id}: seeded {counts}", flush=True)
    else:
        print(f"[dataset] {node_id}: {n} rows"
              f"{' (already seeded)' if seed and n else ''}", flush=True)
    return loader


def reward_sink(loader, node_id: str):
    """Verifier dispatch target for this node (RewardAndScrapeCommand -> harvest)."""
    from dataset import handle_reward_command

    def _sink(cmd):
        status = handle_reward_command(cmd, loader, node_id)
        print(f"[dataset] {node_id}: reward command {status.get('objective_id')!r} -> "
              f"{'harvested' if status.get('harvested') else status.get('reason')}", flush=True)
        return status
    return _sink


def start_reward_listener(node_id: str, loader):
    """Verifier -> pod reward channel on this pod's own reward_<x>_net
    (proposals/reward_channel/DESIGN.md). Needs the dataset to harvest into."""
    if loader is None:
        print(f"[reward] {node_id}: no dataset; reward listener disabled", flush=True)
        return None
    log = lambda m: print(m, flush=True)  # noqa: E731
    harvest = reward_sink(loader, node_id)
    loop = None
    try:                            # pod negotiation loop (proposals/pod_loop/DESIGN.md)
        import pod_loop
        loop = pod_loop.from_env(node_id, loader, harvest, log=log)
    except Exception as e:          # the reward path still works without it
        print(f"[loop] {node_id}: pod loop unavailable: {e}", flush=True)
    try:
        import reward_channel
        listener = reward_channel.from_env(loop.on_reward if loop else harvest, log=log,
                                           objective_sink=loop.on_objective if loop else None)
        if listener and loop:
            loop.start()
        return listener.start() if listener else None
    except Exception as e:          # stay inspectable; the verifier sees a failed delivery
        print(f"[reward] {node_id}: listener unavailable: {e}", flush=True)
        return None


def main() -> int:
    node_id = os.environ.get("NODE_ID", "node_?")
    check_only = "--check-only" in sys.argv
    seed = "--seed" in sys.argv or os.environ.get("SEED_DATASET", "") == "1"
    _banner(node_id)
    load_character_prompt()
    check_encoders()
    check_vllm()
    if not check_only:
        loader = None
        try:
            loader = open_dataset(node_id, seed=seed)
        except Exception as e:      # keep the pod inspectable instead of crash-looping
            print(f"[dataset] {node_id}: unavailable: {e}", flush=True)
        start_reward_listener(node_id, loader)
    print(json.dumps({"node_id": node_id, "phase": 2, "status": "seam-check-complete"}),
          flush=True)
    if check_only:
        return 0
    run_ring(node_id)
    return 0


def run_ring(node_id: str) -> None:
    """Start the Phase-3 vector-ring daemon; fall back to idle heartbeat if the
    ring isn't configured (missing keys/peer) so the pod stays inspectable
    instead of crash-looping under restart:unless-stopped."""
    import asyncio
    try:
        from ring.config import RingConfig
        from ring.daemon import RingDaemon
        cfg = RingConfig.from_env()
    except Exception as e:
        print(f"[{node_id}] ring not configured ({e}); idling. Ctrl-C to stop.", flush=True)
        while True:
            time.sleep(30)
            print(f"[{node_id}] heartbeat (ring idle)", flush=True)
        return

    async def _serve():
        daemon = RingDaemon(cfg)
        await daemon.start()
        print(f"[{node_id}] ring daemon up; waiting for upstream vectors.", flush=True)
        await asyncio.Event().wait()
    asyncio.run(_serve())


if __name__ == "__main__":
    raise SystemExit(main())
