"""Container entrypoint: `python -m verifier`.

Builds the network dispatcher from the mounted reward keys and holds an
ObjectiveVerifier wired to it. The verifier listens on nothing: the reward
channel is push-only (proposals/reward_channel/DESIGN.md).

With OBJECTIVES_FILE and OUTBOX_ROOT set it runs the live pod loop
(proposals/pod_loop/DESIGN.md): it pushes one objective at a time to its pod,
reads the pod's outcome from $OUTBOX_ROOT/<node_id> (read-only mounts),
scores it and pushes the reward. Otherwise it only idles.
"""

import os
import time

from . import ObjectiveVerifier
from .net_dispatch import NetworkDispatcher


def main() -> int:
    dispatcher = NetworkDispatcher.from_env()
    verifier = ObjectiveVerifier(node_ids=tuple(dispatcher.routes),
                                 dispatch=dispatcher.sinks())
    objectives = os.environ.get("OBJECTIVES_FILE", "")
    outbox_root = os.environ.get("OUTBOX_ROOT", "")
    if objectives and outbox_root and os.path.exists(objectives):
        from .intake import OutboxIntake
        from .loop import LiveLoop, load_objectives
        for obj in load_objectives(objectives):
            if obj.node_id in verifier.node_ids:
                verifier.add_objective(obj)
        intake = OutboxIntake(verifier,
                              {n: os.path.join(outbox_root, n) for n in dispatcher.routes},
                              {n: r[2] for n, r in dispatcher.routes.items()},
                              log=lambda m: print(m, flush=True))
        order = [n for n in os.environ.get("LOOP_ORDER", "node_c,node_b,node_a").split(",") if n]
        loop = LiveLoop(verifier, dispatcher.assign, intake, order,
                        timeout_s=float(os.environ.get("LOOP_TIMEOUT_S", "1800")),
                        log=lambda m: print(m, flush=True))
        print(f"[verifier] up; live loop over {order}; pending "
              f"{ {n: verifier.pending(n) for n in verifier.node_ids} }", flush=True)
        loop.run(float(os.environ.get("LOOP_POLL_S", "2")))
        return 0
    print(f"[verifier] up; unicast reward routes: {sorted(dispatcher.routes)}; "
          f"no OBJECTIVES_FILE/OUTBOX_ROOT, so no live loop (idle)", flush=True)
    while True:
        time.sleep(60)
        print(f"[verifier] heartbeat; pending "
              f"{ {n: verifier.pending(n) for n in verifier.node_ids} }", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
