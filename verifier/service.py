"""
ObjectiveVerifier — external meta-orchestrator for the negotiation build.

Holds three theme-matched, mutually isolated objective queues (one per node).
A node may only pull and complete its OWN objectives. On completion the verifier
scores the outcome and emits a RewardAndScrapeCommand UNICAST to the owning node
only — the other two nodes are never signalled and never paused.

This is the negotiation-scoped form: queues hold negotiation scenarios, the
reward is the manipulation-discounted utility, and "scrape" means the owning
node harvests the winning path from its OWN local dataset. No remote workers.
"""

from collections import defaultdict, deque
from typing import Callable, Deque, Dict, Optional

from .command import Objective, Outcome, RewardAndScrapeCommand
from .scoring import classify_near_miss, compute_reward

Dispatch = Callable[[RewardAndScrapeCommand], None]


class CrossNodeError(PermissionError):
    """Raised when a node touches an objective that isn't its own."""


class ObjectiveVerifier:
    def __init__(self, node_ids=("node_a", "node_b", "node_c"),
                 dispatch: Optional[Dict[str, Dispatch]] = None):
        self.node_ids = tuple(node_ids)
        self._queues: Dict[str, Deque[Objective]] = {n: deque() for n in self.node_ids}
        self._active: Dict[str, Objective] = {}          # objective_id -> Objective
        # Per-node unicast sinks. Default sinks just record, for tests/telemetry.
        self._sent: Dict[str, list] = defaultdict(list)
        self._dispatch: Dict[str, Dispatch] = dispatch or {
            n: (lambda cmd, _n=n: self._sent[_n].append(cmd)) for n in self.node_ids
        }

    # ---- queue management (theme-matched, per node) ----
    def add_objective(self, obj: Objective) -> None:
        if obj.node_id not in self._queues:
            raise ValueError(f"unknown node {obj.node_id!r}")
        self._queues[obj.node_id].append(obj)

    def pull(self, node_id: str) -> Optional[Objective]:
        """A node pulls its NEXT own objective. Cannot pull another node's."""
        self._require_known(node_id)
        q = self._queues[node_id]
        if not q:
            return None
        obj = q.popleft()
        self._active[obj.objective_id] = obj
        return obj

    def pending(self, node_id: str) -> int:
        self._require_known(node_id)
        return len(self._queues[node_id])

    # ---- completion -> unicast reward ----
    def complete(self, node_id: str, outcome: Outcome) -> RewardAndScrapeCommand:
        self._require_known(node_id)
        obj = self._active.get(outcome.objective_id)
        if obj is None:
            raise KeyError(f"objective {outcome.objective_id!r} is not active")
        # Ownership: the completer, the outcome, and the objective must agree.
        if not (obj.node_id == node_id == outcome.node_id):
            raise CrossNodeError(
                f"{node_id!r} cannot complete objective owned by {obj.node_id!r}")

        reward, utility = compute_reward(obj, outcome)
        del self._active[outcome.objective_id]
        nxt = self._queues[node_id][0].objective_id if self._queues[node_id] else None

        # A win harvest and a near-miss harvest are mutually exclusive (win needs
        # reward > 0, near-miss needs reward <= 0); both need a row id to harvest
        # from. The owning node's own dataset decides whether that id exists.
        harvest = bool(outcome.agreement_reached and reward > 0.0
                       and outcome.winning_scenario_id)
        near_miss = bool(not harvest and outcome.winning_scenario_id
                         and classify_near_miss(obj, outcome))
        cmd = RewardAndScrapeCommand(
            node_id=node_id,
            objective_id=outcome.objective_id,
            reward=reward,
            utility=utility,
            harvest=harvest,
            winning_scenario_id=outcome.winning_scenario_id,
            near_miss=near_miss,
            # the row the node negotiated (reported in winning_scenario_id either
            # way) is the harvest source for a near-miss too
            near_miss_scenario_id=outcome.winning_scenario_id if near_miss else "",
            next_objective_id=nxt,
            note="negotiation outcome; unicast to owner only",
        )
        self._emit(cmd)                 # unicast: owner only
        return cmd

    # ---- internals ----
    def _emit(self, cmd: RewardAndScrapeCommand) -> None:
        sink = self._dispatch.get(cmd.node_id)
        if sink is None:
            raise ValueError(f"no dispatch sink for {cmd.node_id!r}")
        sink(cmd)                        # exactly one node is signalled

    def _require_known(self, node_id: str) -> None:
        if node_id not in self._queues:
            raise ValueError(f"unknown node {node_id!r}")

    def sent_to(self, node_id: str) -> list:
        """Commands delivered to a node (default sinks only)."""
        return list(self._sent.get(node_id, []))
