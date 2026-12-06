"""
Live pod loop, verifier side (proposals/pod_loop/DESIGN.md).

One objective in flight across ALL pods at a time: the three pods share one
model server (the RX 570), so the verifier hands out the next objective only
when the last one has been scored or has timed out.

  step():
    1. poll the outboxes (verifier/intake.py); a scored outcome ends the
       objective in flight, and its reward has already been pushed;
    2. an objective with no outcome after `timeout_s` is abandoned (no reward;
       a late outcome is refused as not active);
    3. nothing in flight: pull the next pending objective, taking the nodes in
       `order` round-robin, and push it to its pod over :9200. A refused or
       failed push puts it back at the head of its queue; after `max_tries`
       failed pushes it is abandoned.
"""

import json
import time
from typing import Callable, Dict, Iterable, List, Optional

from .command import Objective
from .intake import OutboxIntake
from .service import ObjectiveVerifier


def load_objectives(path: str) -> List[Objective]:
    """JSONL, one Objective per line (scripts/make_objectives.py writes it)."""
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(Objective(**json.loads(line)))
    return out


class LiveLoop:
    def __init__(self, verifier: ObjectiveVerifier, assign: Callable[[str, Objective], dict],
                 intake: OutboxIntake, order: Iterable[str], timeout_s: float = 1800.0,
                 max_tries: int = 3, log: Callable = print, clock: Callable = time.monotonic):
        self.verifier, self.assign, self.intake = verifier, assign, intake
        self.order = [n for n in order if n in verifier.node_ids]
        self.timeout_s, self.max_tries, self.log, self.clock = timeout_s, max_tries, log, clock
        self.in_flight: Optional[Dict] = None
        self._next = 0
        self._tries: Dict[str, int] = {}
        self.abandoned: List[str] = []

    def step(self) -> List[Dict]:
        done = self.intake.poll()
        f = self.in_flight
        if f and self.verifier.active(f["objective_id"]) is None:
            self.in_flight = None                        # scored (reward pushed)
        elif f and self.clock() - f["since"] > self.timeout_s:
            self.verifier.abandon(f["objective_id"])
            self.abandoned.append(f["objective_id"])
            self.log(f"[loop] {f['node_id']}: {f['objective_id']} timed out after "
                     f"{self.timeout_s:.0f}s; abandoned, no reward")
            self.in_flight = None
        if self.in_flight is None:
            self._dispatch_next()
        return done

    def _dispatch_next(self) -> None:
        for i in range(len(self.order)):
            node = self.order[(self._next + i) % len(self.order)]
            if not self.verifier.pending(node):
                continue
            self._next = (self._next + i + 1) % len(self.order)
            obj = self.verifier.pull(node)
            try:
                reply = self.assign(node, obj)
            except Exception as e:
                n = self._tries[obj.objective_id] = self._tries.get(obj.objective_id, 0) + 1
                if n >= self.max_tries:
                    self.verifier.abandon(obj.objective_id)
                    self.abandoned.append(obj.objective_id)
                    self.log(f"[loop] {node}: {obj.objective_id} refused {n}x ({e}); abandoned")
                else:
                    self.verifier.requeue(obj.objective_id)
                    self.log(f"[loop] {node}: {obj.objective_id} not taken ({e}); requeued")
                return
            self.in_flight = {"node_id": node, "objective_id": obj.objective_id,
                              "since": self.clock()}
            self.log(f"[loop] {node}: assigned {obj.objective_id} "
                     f"({obj.dataset} #{obj.scenario_index}, target {obj.target_value:g}); "
                     f"pod says {reply.get('reason')!r}")
            return

    def idle(self) -> bool:
        return self.in_flight is None and not any(self.verifier.pending(n) for n in self.order)

    def run(self, interval_s: float = 2.0, until_idle: bool = False) -> None:
        while True:
            self.step()
            if until_idle and self.idle():
                return
            time.sleep(interval_s)
