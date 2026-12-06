# Near-miss mining & difficulty-tier curriculum

Status: implemented (Phase 4 extension). Scope: negotiation only (CLAUDE.md §0).

Two data-pipeline upgrades from the vision-board learning critique, mapped to
negotiation signals and dropped of every ARTEX/HexStrike reference. **Neither
changes the paper's math** — utility, the manipulation discount, the reward and
the 392-state Q-learning update are untouched (Phase 5 `utility-sign alignment`
and `392-state coverage` still pass).

## 1. Near-miss mining (failure-mode mining)

The dataset only ever grew from wins, so the policy saw survivorship-biased
paths. A **near-miss** is a match that ended within 10% of a deal but was not a
harvestable win. It is harvested as a hard negative beside the wins.

- **Classifier** (`verifier/scoring.classify_near_miss`, band `NEAR_MISS_BAND =
  0.10`): a near-miss is *not* a win and has clipped utility magnitude
  `|O_i| ≤ 0.10`. The magnitude rule also excludes the walk-away sentinel
  `A_i = 0` (then `|O_i| = 1`), so a no-progress walk-away stays a plain failure
  while a close walk-away or an agreement that just fell short is mined. A win
  and a near-miss are mutually exclusive (reward > 0 vs reward ≤ 0).
- **Command** (`verifier/command.RewardAndScrapeCommand`): new `near_miss` flag
  and `near_miss_scenario_id`. `service.complete` sets them; `harvest` and
  `near_miss` are never both true.
- **Harvester** (`emomas/dataset/harvester.harvest_near_miss_path`): mirrors the
  win harvester — backward lineage, 1 `scenario_near_miss` (always kept) + 2–4
  `near_miss_counterfactual`, cosine > 0.88 dedup, epoch + 1. `is_winning` stays
  0 and the harvested-from row is **not** flagged
  (`commit_harvest(mark_winning=False)`). Idempotent per objective via the
  existing `emomas_harvest_log`.
- **Sampling** (`store.py`): new strata `scenario_near_miss` (weight 2.0, below
  the 3.0 wins) and `near_miss_counterfactual` (1.0). Each synthetic stratum is
  capped at its empirical parent's mass, so variations never outnumber the
  empirical rows (`_SYNTH_CAP`).

The win/near-miss split is the preference pair a later offline DPO/LoRA export
would use (chosen = win, rejected = near-miss); that export is out of scope here.

## 2. Difficulty-tier curriculum

Situation cards already carry a `tier` field (`emomas/character/cards.py`):
1 = wide zone, no events; 2 = narrower zone + a secret; 3 = narrow zone,
secrets and events. This is a **policy over that field, not a second field**.

- `emomas/dataset/curriculum.CurriculumScheduler` walks the tiers from a rolling
  window of recent match outcomes: promote when the window's mean credit
  (win = 1.0, near-miss = 0.5, fail = 0.0) ≥ 0.75 and a harder tier exists;
  demote when ≤ 0.25. The dead band between the thresholds plus clearing the
  window on every change gives hysteresis (no boundary thrash).
- **Step-driven, never lap-driven** (Addi, 2026-12-06: there is no lap 2 — one
  round is the same three people in the same order, one step is two of them
  talking). The scheduler advances purely by accumulating per-match outcomes; it
  never relies on replaying or starting a lap.
- Integration (situation cards PR, `emomas/character/cards.py`): pass
  `scheduler.select_tier()` as `tier` to `slot_queue(slot, cards, queues,
  tier=…)`, which filters the slot's draw pool to that tier;
  `pick_card(queue, next_draw(state_dir, slot))` then draws (the draw is
  persisted per slot, no replays). Wiring point is `run_card_schedule` in
  `scripts/run_character_match.py`. `result_from_command` turns a
  `RewardAndScrapeCommand` into the `win`/`near_miss`/`fail` signal, so the same
  verifier outcome drives both harvesting and the curriculum. The scheduler is
  JSON-serialisable (`to_dict`/`from_dict`) for a pod to persist in its mem_bank.

## 3. Interaction with points scoring

Cards are scored as points, every side is `higher_is_better`, and `T_i` is the
side's reservation, so `O_i = (A_i − T_i) / T_i`: a deal at the floor scores 0
and better deals score above 0 (Addi, 2026-12-06). Both features are unit- and
sign-agnostic — they read `O_i` through `compute_utility`, so nothing here
changes for the points scheme. Consequences worth noting: a win needs `O_i > 0`
(surplus above the reservation); a deal exactly at the floor (`O_i = 0`) is not
a win and is mined as a near-miss (a zero-surplus hard negative); and the
`|O_i|` walk-away sentinel (`A_i = 0` ⇒ `O_i = −1`) is still excluded.

## Checks
`python emomas/dataset/selftest.py` (near-miss harvest, sampling cap, curriculum
tiers, everyday-domains replay now counting near-misses) and
`python verifier/selftest.py` (near-miss classification + command wiring).
