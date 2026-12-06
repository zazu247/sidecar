"""
Unified Canonical Envelope for the per-node emomas_master_dataset (CLAUDE.md §6).

Negotiation data only. The psychological_fields are negotiation constructs
(objective_risk, emotional_trigger, compromise_lever, decision_dilemma) scored
over benchmark scenarios — never applied to real people or to security targets.
"""

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

# skill_seed            : Stage-0 CSV root (epoch 0, no parent)
# scenario_win          : empirical verified win (harvested from a winning row)
# win_counterfactual    : synthetic variation of a scenario_win
# scenario_near_miss     : empirical negotiation that fell just short of a win
#                          (CLAUDE.md §6: failure-mode mining — the "rejected"
#                          side of a preference pair, never a win)
# near_miss_counterfactual: synthetic variation of a scenario_near_miss
SOURCE_ORIGINS = ("skill_seed", "scenario_win", "win_counterfactual",
                  "scenario_near_miss", "near_miss_counterfactual")
UTILITY_DIRECTIONS = ("lower_is_better", "higher_is_better")
PSYCH_KEYS = ("objective_risk", "emotional_trigger", "compromise_lever", "decision_dilemma")

# Fixed column order (shared by the DDL and the store).
COLUMNS = (
    "global_id", "dataset_id", "parent_global_id", "source_origin", "evolution_epoch",
    "negotiator_role", "opponent_role", "target_value", "opponent_demand", "metric_unit",
    "utility_direction", "constant_anchor", "state_calibration", "risk_and_constraints",
    "psychological_fields", "tension_archetype", "domain_payload", "embedding",
    "is_winning", "created_unix_ms",
)
_JSON_COLS = ("state_calibration", "risk_and_constraints", "psychological_fields",
             "domain_payload", "embedding")


def new_global_id(dataset_id: str) -> str:
    return f"{dataset_id}:{uuid.uuid4().hex[:12]}"


@dataclass
class CanonicalRow:
    dataset_id: str
    source_origin: str
    utility_direction: str
    negotiator_role: str = ""
    opponent_role: str = ""
    target_value: Optional[float] = None          # T_i
    opponent_demand: str = ""                      # ~8% "N/A" sentinels
    metric_unit: str = ""
    constant_anchor: str = ""
    tension_archetype: str = ""
    evolution_epoch: int = 0
    parent_global_id: Optional[str] = None
    state_calibration: Dict[str, Any] = field(default_factory=dict)
    risk_and_constraints: Dict[str, Any] = field(default_factory=dict)
    psychological_fields: Dict[str, Any] = field(default_factory=dict)
    domain_payload: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    is_winning: bool = False
    global_id: str = ""
    created_unix_ms: int = 0

    def __post_init__(self):
        if self.source_origin not in SOURCE_ORIGINS:
            raise ValueError(f"bad source_origin {self.source_origin!r}")
        if self.utility_direction not in UTILITY_DIRECTIONS:
            raise ValueError(f"bad utility_direction {self.utility_direction!r}")
        # normalise psychological_fields to exactly the 4 keys
        pf = {k: self.psychological_fields.get(k, "") for k in PSYCH_KEYS}
        extra = set(self.psychological_fields) - set(PSYCH_KEYS)
        if extra:
            raise ValueError(f"unknown psychological_fields: {sorted(extra)}")
        self.psychological_fields = pf
        # a seed is always a root; every derived row has a parent
        if (self.source_origin == "skill_seed") != (self.parent_global_id is None):
            raise ValueError(f"{self.source_origin} row must "
                             f"{'not ' if self.source_origin == 'skill_seed' else ''}"
                             f"have a parent_global_id")
        if not self.global_id:
            self.global_id = new_global_id(self.dataset_id)
        if not self.created_unix_ms:
            self.created_unix_ms = int(time.time() * 1000)

    def text_blob(self) -> str:
        """Concatenated text used to compute the dedup embedding."""
        parts = [self.negotiator_role, self.opponent_role, self.tension_archetype,
                 self.metric_unit, self.constant_anchor, self.opponent_demand]
        parts += [str(v) for v in self.psychological_fields.values()]
        parts += [str(v) for v in self.domain_payload.values()]
        return " ".join(p for p in parts if p)

    def to_db_tuple(self) -> tuple:
        d = asdict(self)
        out = []
        for col in COLUMNS:
            v = d[col]
            if col in _JSON_COLS:
                v = json.dumps(v) if v is not None else None
            elif col == "is_winning":
                v = 1 if v else 0
            out.append(v)
        return tuple(out)

    @classmethod
    def from_db_row(cls, row: Dict[str, Any]) -> "CanonicalRow":
        d = dict(row)
        for col in _JSON_COLS:
            v = d.get(col)
            if isinstance(v, (bytes, bytearray, memoryview)):
                v = bytes(v).decode("utf-8")
            if isinstance(v, str):
                v = json.loads(v)
            d[col] = v            # str from SQLite TEXT, already decoded from JSONB
        d["is_winning"] = bool(d.get("is_winning"))
        return cls(**{k: d[k] for k in d if k in {f for f in COLUMNS}})
