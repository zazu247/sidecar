"""
Winning-path harvester (CLAUDE.md §6, triggered by the verifier's `harvest`).

On a verified negotiation win it:
  1. backward-traverses the direct ancestor lineage from the winning row,
  2. synthesizes 1-2 `scenario_win` rows (children of the winning row) and
     3-5 `win_counterfactual` rows (children of a scenario_win),
  3. drops any candidate that duplicates an existing row (cosine > 0.88),
  4. appends survivors at evolution_epoch = base_epoch + 1.

Synthesis here is deterministic/rule-based (perturb the achieved target, vary
the tension). The optional coherence_vllm offline pass can enrich qualitative
fields later; this keeps the harvester runnable with no GPU.

harvest_near_miss_path is the mirror image for negotiations that fell just short
of a win (CLAUDE.md §6 failure-mode mining): it harvests the branch as hard
negatives (scenario_near_miss + near_miss_counterfactual, is_winning=0) so the
dataset is no longer survivorship-biased toward wins. It changes no scoring math.
"""

import random
from typing import Any, Dict, List, Optional

from .embedding import Embedder, HashingEmbedder, is_duplicate
from .envelope import CanonicalRow
from .store import DuplicateHarvest, UnifiedDatasetLoader


def _derive(base: CanonicalRow, origin: str, epoch: int, parent_id: str,
            note: str, nudge: float) -> CanonicalRow:
    pf = dict(base.psychological_fields)
    pf["decision_dilemma"] = (pf.get("decision_dilemma", "") + f" | {note}").strip(" |")
    payload = dict(base.domain_payload)
    payload["_synth"] = note
    tv = base.target_value
    if tv is not None:
        tv = round(tv * (1.0 + nudge), 4)
    return CanonicalRow(
        dataset_id=base.dataset_id, source_origin=origin,
        utility_direction=base.utility_direction,
        negotiator_role=base.negotiator_role, opponent_role=base.opponent_role,
        target_value=tv, opponent_demand=base.opponent_demand, metric_unit=base.metric_unit,
        constant_anchor=base.constant_anchor,
        tension_archetype=(base.tension_archetype + f"/{note}").strip("/"),
        evolution_epoch=epoch, parent_global_id=parent_id,
        psychological_fields=pf, domain_payload=payload,
        is_winning=(origin == "scenario_win"),
    )


def harvest_winning_path(loader: UnifiedDatasetLoader, winning_global_id: str,
                         embedder: Embedder = None, seed: int = 0,
                         objective_id: Optional[str] = None) -> Dict:
    embedder = embedder or HashingEmbedder()
    rng = random.Random(seed)
    base = loader.get(winning_global_id)
    if base is None:
        raise KeyError(f"winning row {winning_global_id!r} not found")

    lineage = loader.ancestor_lineage(winning_global_id)   # [win, parent, ..., root]
    epoch = base.evolution_epoch + 1
    existing = loader.all_embeddings(dataset_id=base.dataset_id)

    to_insert: List[CanonicalRow] = []
    dropped = 0

    # 1-2 scenario_win rows as children of the winning row
    n_win = rng.randint(1, 2)
    win_rows: List[CanonicalRow] = []
    for j in range(n_win):
        r = _derive(base, "scenario_win", epoch, winning_global_id,
                    note=f"win{j+1}", nudge=-0.05 * (j + 1))  # improved outcome
        r.embedding = embedder(r.text_blob())
        # The primary win (j==0) is the whole point of harvesting a verified win,
        # so it is always kept; extra win variations are dedup-gated.
        if j > 0 and is_duplicate(r.embedding, existing):
            dropped += 1
            continue
        to_insert.append(r)
        existing.append(r.embedding)
        win_rows.append(r)

    # 3-5 win_counterfactual rows as children of the primary scenario_win
    cf_parent = win_rows[0]          # the primary win is always kept
    n_cf = rng.randint(3, 5)
    for j in range(n_cf):
        r = _derive(cf_parent, "win_counterfactual", epoch, cf_parent.global_id,
                    note=f"cf{j+1}", nudge=rng.uniform(-0.15, 0.15))
        r.embedding = embedder(r.text_blob())
        if is_duplicate(r.embedding, existing):
            dropped += 1
            continue
        to_insert.append(r)
        existing.append(r.embedding)

    # One transaction: harvest log (idempotency), the rows, the winner flag.
    # Raises DuplicateHarvest if this objective was already harvested.
    loader.commit_harvest(to_insert, winning_global_id, objective_id=objective_id)
    inserted = [r.global_id for r in to_insert]

    return {
        "winning_global_id": winning_global_id,
        "dataset_id": base.dataset_id,
        "lineage_depth": len(lineage),
        "lineage": lineage,
        "epoch": epoch,
        "inserted": inserted,
        "inserted_count": len(inserted),
        "dropped_duplicates": dropped,
    }


def harvest_near_miss_path(loader: UnifiedDatasetLoader, near_miss_global_id: str,
                           embedder: Embedder = None, seed: int = 0,
                           objective_id: Optional[str] = None) -> Dict:
    """Failure-mode mining (CLAUDE.md §6). The mirror of harvest_winning_path for
    a negotiation that fell just short of a win: harvest the branch as hard
    negatives so the policy stops seeing only survivorship-biased winning paths.

    On a verified near-miss it:
      1. backward-traverses the direct ancestor lineage from the near-miss row,
      2. synthesizes 1 `scenario_near_miss` row (child of the near-miss row) and
         2-4 `near_miss_counterfactual` rows (children of that near-miss),
      3. drops any candidate that duplicates an existing row (cosine > 0.88),
      4. appends survivors at evolution_epoch = base_epoch + 1.

    Near-miss rows are NEVER wins: is_winning stays 0 and the harvested-from row
    is not flagged (commit_harvest(mark_winning=False)). Nothing in the reward,
    utility or Q-learning math changes — this only grows the dataset's negative
    side.
    """
    embedder = embedder or HashingEmbedder()
    rng = random.Random(seed)
    base = loader.get(near_miss_global_id)
    if base is None:
        raise KeyError(f"near-miss row {near_miss_global_id!r} not found")

    lineage = loader.ancestor_lineage(near_miss_global_id)   # [near_miss, parent, ..., root]
    epoch = base.evolution_epoch + 1
    existing = loader.all_embeddings(dataset_id=base.dataset_id)

    to_insert: List[CanonicalRow] = []
    dropped = 0

    # One primary scenario_near_miss row, child of the near-miss row. Like the
    # primary win it is always kept (the point of harvesting this near-miss);
    # the nudge pushes the target the "wrong" way to mark the shortfall.
    primary = _derive(base, "scenario_near_miss", epoch, near_miss_global_id,
                      note="nm", nudge=0.05)
    primary.embedding = embedder(primary.text_blob())
    to_insert.append(primary)
    existing.append(primary.embedding)

    # 2-4 near_miss_counterfactual rows as children of the primary near-miss
    n_cf = rng.randint(2, 4)
    for j in range(n_cf):
        r = _derive(primary, "near_miss_counterfactual", epoch, primary.global_id,
                    note=f"nmcf{j+1}", nudge=rng.uniform(-0.15, 0.15))
        r.embedding = embedder(r.text_blob())
        if is_duplicate(r.embedding, existing):
            dropped += 1
            continue
        to_insert.append(r)
        existing.append(r.embedding)

    # One transaction: harvest log (idempotency) + the rows. No winner flag:
    # a near-miss is a hard negative, not a win.
    loader.commit_harvest(to_insert, near_miss_global_id, objective_id=objective_id,
                          mark_winning=False)
    inserted = [r.global_id for r in to_insert]

    return {
        "near_miss_global_id": near_miss_global_id,
        "dataset_id": base.dataset_id,
        "lineage_depth": len(lineage),
        "lineage": lineage,
        "epoch": epoch,
        "inserted": inserted,
        "inserted_count": len(inserted),
        "dropped_duplicates": dropped,
    }


def handle_reward_command(cmd: Any, loader: UnifiedDatasetLoader, node_id: str,
                          embedder: Embedder = None, seed: Optional[int] = None) -> Dict:
    """Node-side sink for the verifier's RewardAndScrapeCommand (CLAUDE.md §6b).

    Duck-typed on the command's fields (node_id, objective_id, harvest,
    winning_scenario_id, and the optional near_miss / near_miss_scenario_id) so
    the pod does not import the external verifier package. Harvests ONLY from
    this node's own dataset (`loader`):
      - a WIN harvest when the verifier set `harvest` and named a winning row
        that exists here (winning-path harvester), or
      - a NEAR-MISS harvest when the verifier set `near_miss` and named a
        near-miss row that exists here (failure-mode mining).
    The two are mutually exclusive per objective (reward > 0 vs reward <= 0), so
    one objective harvests at most one branch and the harvest log stays 1:1.
    Returns a small status dict; never raises for a skipped harvest.
    """
    if getattr(cmd, "node_id", None) != node_id:
        # Unicast is the verifier's job; refusing here keeps a misrouted
        # command from ever touching another node's dataset.
        raise PermissionError(f"command for {getattr(cmd, 'node_id', None)!r} "
                              f"delivered to {node_id!r}")
    status = {"objective_id": getattr(cmd, "objective_id", None), "harvested": False}
    objective_id = status["objective_id"]
    is_win = bool(getattr(cmd, "harvest", False))
    is_near_miss = bool(getattr(cmd, "near_miss", False))
    if not (is_win or is_near_miss):
        status["reason"] = "no harvest flag set"
        return status

    if is_win:
        kind, row_id = "win", getattr(cmd, "winning_scenario_id", "") or ""
    else:
        kind, row_id = "near_miss", getattr(cmd, "near_miss_scenario_id", "") or ""
    status["kind"] = kind
    if not row_id:
        status["reason"] = f"no {kind} scenario id"
        return status
    if loader.get(row_id) is None:
        status["reason"] = f"{kind} row {row_id!r} not in this node's dataset"
        return status
    if objective_id and loader.harvest_logged(objective_id):
        status["reason"] = "already harvested (duplicate delivery)"
        return status

    harvest_fn = harvest_winning_path if is_win else harvest_near_miss_path
    try:
        res = harvest_fn(loader, row_id, embedder=embedder,
                         seed=seed if seed is not None else 0,
                         objective_id=objective_id)
    except DuplicateHarvest:       # a concurrent delivery won the race
        status["reason"] = "already harvested (duplicate delivery)"
        return status
    status.update(harvested=True, result=res)
    return status
