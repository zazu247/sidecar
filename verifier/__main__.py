"""Container entrypoint: `python -m verifier`.

Builds the network dispatcher from the mounted reward keys and holds an
ObjectiveVerifier wired to it. The verifier listens on nothing: the reward
channel is push-only (proposals/reward_channel/DESIGN.md). Outcome intake from
the pods is not wired yet, so after start-up this process only idles.
"""

import time

from . import ObjectiveVerifier
from .net_dispatch import NetworkDispatcher


def main() -> int:
    dispatcher = NetworkDispatcher.from_env()
    verifier = ObjectiveVerifier(node_ids=tuple(dispatcher.routes),
                                 dispatch=dispatcher.sinks())
    print(f"[verifier] up; unicast reward routes: {sorted(dispatcher.routes)}; "
          f"outcome intake not wired (idle)", flush=True)
    while True:
        time.sleep(60)
        print(f"[verifier] heartbeat; pending "
              f"{ {n: verifier.pending(n) for n in verifier.node_ids} }", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
