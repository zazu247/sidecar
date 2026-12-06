"""
Replay recorded outcomes through the verifier (everyday-task domains).

A recorded outcome in a CSV is a claim, not a verified win. Each one becomes an
Objective + Outcome on a dedicated ObjectiveVerifier whose only sink is the owning
node's handler, so it gets the same scoring (O_i, manipulation discount) and
the same harvest rule (agreement AND reward > 0 AND a row id) as a live
negotiation. Objective ids are stable ("replay:<dataset>:<case_id>"), so the
node's harvest log makes a second replay a no-op.
"""

from typing import Callable, Dict, Iterable, List

from .command import Objective, Outcome, RewardAndScrapeCommand
from .service import ObjectiveVerifier

# A row flagged "Manipulation_Flag = yes" is scored as half-manipulated.
MANIPULATED_RATE = 0.5


def replay(node_id: str, dataset: str, records: Iterable[Dict], scenario_ids: Dict[str, str],
           sink: Callable[[RewardAndScrapeCommand], object]) -> Dict[str, int]:
    """records: dicts from dataset.recorded_outcomes(); scenario_ids: case_id ->
    the node's own seeded global_id. Returns counts."""
    statuses: List[object] = []
    v = ObjectiveVerifier(node_ids=(node_id,),
                          dispatch={node_id: lambda cmd: statuses.append(sink(cmd))})
    counts = dict(replayed=0, agreements=0, walk_aways=0, harvest_flagged=0,
                  near_miss_flagged=0, not_rewarded=0, missing_scenario=0,
                  harvested=0, near_miss_harvested=0, already_harvested=0)
    cmds: List[RewardAndScrapeCommand] = []
    for i, r in enumerate(records):
        gid = scenario_ids.get(str(r["case_id"]))
        if not gid:
            counts["missing_scenario"] += 1
            continue
        oid = f"replay:{dataset}:{r['case_id']}"
        v.add_objective(Objective(oid, node_id, "recorded_outcome", dataset, i,
                                  float(r["target"]), r["direction"], r.get("unit", "")))
        v.pull(node_id)
        cmd = v.complete(node_id, Outcome(
            oid, node_id, bool(r["agreement"]),
            float(r["agreed_value"]) if r["agreement"] else 0.0,
            MANIPULATED_RATE if r.get("manipulated") else 0.0,
            winning_scenario_id=gid))
        cmds.append(cmd)
        counts["replayed"] += 1
        counts["agreements" if r["agreement"] else "walk_aways"] += 1
        if cmd.harvest:
            counts["harvest_flagged"] += 1
        elif cmd.near_miss:
            counts["near_miss_flagged"] += 1
        else:
            counts["not_rewarded"] += 1
        st = statuses[-1] if statuses else None
        if isinstance(st, dict):          # the node's handle_reward_command status
            if st.get("harvested"):
                counts["near_miss_harvested" if st.get("kind") == "near_miss"
                        else "harvested"] += 1
            elif "already harvested" in str(st.get("reason", "")):
                counts["already_harvested"] += 1
    return counts
