"""
Pod negotiation loop, pod side (proposals/pod_loop/DESIGN.md).

  verifier --objective (:9200, signed)--> PodLoop.on_objective   (accept or refuse)
  worker:   scenario from the pod's own data -> play_match (this pod's character
            as creditor vs an in-pod house debtor) -> signed file in /outbox
  verifier reads /outbox (read-only), scores it, pushes the reward:
  verifier --reward (:9200, signed)----> PodLoop.on_reward -> harvest + learn

One negotiation at a time; a second objective while busy is refused (the
verifier then requeues it). The pod never sends anything on the network to the
verifier: the outcome leaves only as the outbox file, and the reply on :9200 is
only {"ok", "reason"}.

The opponent lives inside the pod: pods never negotiate with each other here
(that is the host-side character match, CLAUDE.md §6c). The house debtor has
no character file, no notes and no saved state; it only gives the pod's
character someone to negotiate with.
"""

import math
import os
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional

SUPPORTED = ("debt",)          # character matches (character/match.py) are debt-only today
HOUSE_TACTICS = {
    "vanilla": "You want as many days to pay as you can get, but you do want to settle.",
}


class HouseDebtor:
    """Duck-typed stand-in for a Character on the debtor side of play_match."""

    character_id = "house_debtor"
    version = "1"

    def __init__(self, node_id: str, tactic: str = "vanilla"):
        if tactic not in HOUSE_TACTICS:
            raise ValueError(f"unknown house debtor tactic {tactic!r}")
        self.node_id, self.tactic = node_id, tactic

    def owner(self) -> Dict[str, str]:
        return {"slot": self.node_id, "character_id": self.character_id, "version": self.version}

    def system_message(self, notes: List[Any], role: Optional[str] = None) -> str:
        return ("You represent a business that owes money and is negotiating a payment "
                "timeline with its creditor. Be realistic and courteous. "
                + HOUSE_TACTICS[self.tactic]
                + " Never threaten, guilt-trip or invent deadlines.")

    def add_win(self, win: Dict[str, Any]) -> None:      # learns nothing, keeps nothing
        pass

    def save_emotion_model(self, model) -> None:
        pass


class NullRetriever:
    notes: List[Any] = []

    def search(self, query: str, k: int = 3) -> List[Any]:
        return []


def find_seed_row(rows: List[Dict], scenario: Dict) -> str:
    """The pod's own skill_seed row this debt scenario came from; "" unless
    exactly one row matches (then nothing is harvested, but it is still scored)."""
    meta = scenario.get("metadata", {})
    target = float(scenario["seller"]["target_price"])

    def close(a, b):
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6)
        except (TypeError, ValueError):
            return False

    hits = [r["global_id"] for r in rows
            if close(r.get("target_value"), target)
            and close((r.get("state_calibration") or {}).get("outstanding_balance_usd"),
                      meta.get("outstanding_balance"))
            and close((r.get("state_calibration") or {}).get("days_overdue"), meta.get("days_overdue"))
            and str((r.get("domain_payload") or {}).get("Business Sector", "")).strip()
            == str(meta.get("business_sector", "")).strip()]
    return hits[0] if len(hits) == 1 else ""


def debt_scenario(data_dir: str, index: int) -> Dict:
    from utils.preprocessing import preprocess_debt_scenarios
    rows = preprocess_debt_scenarios(os.path.join(data_dir, "credit_recovery_scenarios.csv"),
                                     n_scenarios=index + 1)
    if index >= len(rows):
        raise IndexError(f"debt scenario {index} not found ({len(rows)} rows)")
    return rows[index]


class PodLoop:
    """make_side(): the pod's own creditor Side (character, emotion model, RAG).
    load_scenario(dataset, index) -> scenario dict. seed_rows(dataset) -> rows of
    the pod's own dataset. harvest(cmd) -> the existing reward sink (harvest)."""

    def __init__(self, node_id: str, outbox, chat, make_side: Callable[[], Any],
                 load_scenario: Callable[[str, int], Dict],
                 seed_rows: Callable[[str], List[Dict]],
                 harvest: Callable[[Any], Dict], max_turns: int = 8,
                 house_tactic: str = "vanilla", log: Callable = print):
        self.node_id, self.outbox, self.chat = node_id, outbox, chat
        self.make_side, self.load_scenario, self.seed_rows = make_side, load_scenario, seed_rows
        self.harvest, self.max_turns, self.log = harvest, max_turns, log
        self.house_tactic = house_tactic
        self._side = None
        self._jobs: "queue.Queue" = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._busy: Optional[str] = None
        self._played: Dict[str, Dict] = {}        # objective_id -> result awaiting its reward
        self.written: List[str] = []
        self.errors: List[str] = []

    # ---- :9200 sinks ----
    def on_objective(self, cmd) -> Dict:
        if getattr(cmd, "node_id", None) != self.node_id:
            return {"ok": False, "reason": "wrong node"}
        if cmd.dataset not in SUPPORTED:
            return {"ok": False, "reason": f"unsupported dataset {cmd.dataset}"}
        with self._lock:
            if self._busy:
                return {"ok": False, "reason": f"busy with {self._busy}"}
            self._busy = cmd.objective_id
        self._jobs.put(cmd)
        return {"ok": True, "reason": "accepted"}

    def on_reward(self, cmd) -> Dict:
        status = self.harvest(cmd)
        res = self._played.pop(getattr(cmd, "objective_id", ""), None)
        if res is not None and self._side is not None:
            from character.match import learn
            res["scores"] = {"creditor": {"reward": float(cmd.reward)}}
            try:
                learn(self._side, res)
                self.log(f"[loop] {self.node_id}: learned from {cmd.objective_id} "
                         f"(reward {cmd.reward:.4f})")
            except Exception as e:
                self.log(f"[loop] {self.node_id}: learning from {cmd.objective_id} failed: {e}")
        return status

    # ---- worker ----
    def start(self) -> "PodLoop":
        threading.Thread(target=self._work, daemon=True, name=f"pod-loop-{self.node_id}").start()
        self.log(f"[loop] {self.node_id}: waiting for objectives")
        return self

    def _work(self) -> None:
        while True:
            cmd = self._jobs.get()
            try:
                self.run_one(cmd)
            except Exception as e:                 # stay up; the verifier times the objective out
                self.errors.append(f"{cmd.objective_id}: {e}")
                self.log(f"[loop] {self.node_id}: {cmd.objective_id} failed: {type(e).__name__}: {e}")
            finally:
                with self._lock:
                    self._busy = None

    def run_one(self, cmd) -> str:
        from character.match import Side, play_match
        from models.bayesian_multiagent import BayesianTransitionModel
        scenario = self.load_scenario(cmd.dataset, int(cmd.scenario_index))
        if not math.isclose(float(scenario["seller"]["target_price"]), float(cmd.target_value)):
            raise ValueError(f"scenario target {scenario['seller']['target_price']} != "
                             f"objective target {cmd.target_value}")
        row_id = find_seed_row(self.seed_rows(cmd.dataset), scenario)
        if self._side is None:
            self._side = self.make_side()
        house = Side(HouseDebtor(self.node_id, self.house_tactic), BayesianTransitionModel(),
                     NullRetriever(), theta=self._side.theta)
        t0 = time.time()
        res = play_match(scenario, self._side, house, self.chat, cmd.objective_id,
                         scenario_type="debt", max_turns=self.max_turns, score=False)
        self._played[cmd.objective_id] = res
        path = self.outbox.write(cmd.objective_id, "creditor", row_id, res["transcript"],
                                 claimed={"agreement": res["agreement"], "agreed": res["agreed"],
                                          "turns": res["turns"]})
        self.written.append(path)
        self.log(f"[loop] {self.node_id}: {cmd.objective_id} done in {time.time() - t0:.0f}s "
                 f"({res['turns']} turns, agreement={res['agreement']}, agreed={res['agreed']}); "
                 f"row {row_id or 'none'}; outcome in {os.path.basename(path)}")
        return path


def from_env(node_id: str, loader, harvest: Callable, log: Callable = print) -> Optional[PodLoop]:
    """The pod's loop from its environment: OUTBOX_DIR + reward key, its seated
    character, its own dataset. None if the outbox is not configured."""
    import outbox as outbox_mod
    ob = outbox_mod.Outbox.from_env(node_id)
    if ob is None:
        log(f"[loop] {node_id}: OUTBOX_DIR or reward key missing; pod loop disabled")
        return None
    from character.character import Character
    from character.embedder import make_embedder
    from character.llm import StatelessChat
    from character.manipulation import load_theta
    from character.match import Side
    from character.retriever import Retriever
    from models.bayesian_multiagent import BayesianTransitionModel
    data_dir = os.environ.get("SCENARIO_DATA_DIR",
                              os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))

    def make_side():
        ch = Character.from_env()
        model = BayesianTransitionModel()
        ch.load_emotion_model(model)
        ret = Retriever.load(ch, make_embedder())
        return Side(ch, model, ret, theta=load_theta())

    def load_scenario(dataset: str, index: int) -> Dict:
        if dataset != "debt":
            raise ValueError(f"unsupported dataset {dataset}")
        return debt_scenario(data_dir, index)

    return PodLoop(node_id, ob, StatelessChat(), make_side, load_scenario,
                   loader.seed_rows if loader is not None else (lambda ds: []),
                   harvest, max_turns=int(os.environ.get("LOOP_MAX_TURNS", "8")),
                   house_tactic=os.environ.get("HOUSE_DEBTOR_TACTIC", "vanilla"), log=log)
