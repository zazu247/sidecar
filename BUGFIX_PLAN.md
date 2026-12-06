# Bug-fix log (2026-12-05)

Part A: the first round of fixes, in `emomas/dataset/` and `verifier/`.
Part B: the 21 planned items, now resolved, plus the bugs I found while fixing
them. Everything is checked against CLAUDE.md and the EmoMAS paper
(arXiv 2604.07003v2).

---
## Part A — fixed

| # | Bug | Fix | Where |
|---|-----|-----|-------|
| 1 | `created_unix_ms INTEGER` overflows 32-bit Postgres INTEGER; `target_value REAL` is float4 | `BIGINT` / `DOUBLE PRECISION`; added CHECKs on `source_origin`, `utility_direction`, `is_winning`, `evolution_epoch`, and "seed ⇔ no parent"; SQLite FKs switched on | `dataset/schema.py` |
| 2 | `all_embeddings()` crashed on Postgres JSONB (already-decoded lists) | decode only str/bytes; same for `CanonicalRow.from_db_row` | `dataset/store.py`, `dataset/envelope.py` |
| 3 | Nothing acted on the verifier's `harvest` flag | `handle_reward_command(cmd, loader, node_id)`: owner-only, needs `harvest` + a row that exists in this node's dataset; refuses misrouted commands | `dataset/harvester.py` |
| 4 | Sampling boosted synthetic counterfactuals like real wins and wasn't stratified | two-stage stratified sampler; per-stratum weights (seed 1, win 3, counterfactual 1); counterfactual mass capped at win mass; deterministic per seed | `dataset/store.py` |
| 5a | All 4 datasets shared one RNG seed; N/A share came out at 2% | per-dataset seed (crc32); exactly round(8% × rows) N/A sentinels | `dataset/seeder.py` |
| 5b | CSVs have unquoted commas: disaster 100/100, healthcare 94/100, education 25/100 rows shifted or dropped | `csv_repair.py` merges the space-led fragments back, validated per column; healthcare rows 35-100 lack `Surgeon_Availability_Reason`, which is filled with "" and counted (`repaired_missing_column`). Rows kept: 397/400 (was 379, many misaligned) | `dataset/csv_repair.py`, `dataset/seeder.py` |
| 5c | `state_calibration` / `risk_and_constraints` always `{}` | filled from numeric/risk columns per dataset | `dataset/seeder.py` |
| 5d | Two psych keys read the same column (disaster, education) | `decision_dilemma` now derived (endurance vs ETA; robot vs student bedtime) | `dataset/seeder.py` |
| 5e | Bedtime after midnight parsed as 0-2 h (breaks lower_is_better) | `bedtime` kind, now minutes past 8 PM: 12:30 AM → 270 (B-15) | `dataset/seeder.py` |
| 6 | Winning row never flagged | `mark_winning()` after harvest; harvest inserts in one transaction | `dataset/harvester.py`, `dataset/store.py` |
| 7 | `verifier/scoring.compute_utility` treated unknown direction as higher_is_better | both copies raise `ValueError`; parity test added | `verifier/scoring.py`, `dataset/utility.py` |
| 8 | `cosine()` assumed unit vectors | true cosine (normalises) | `dataset/embedding.py` |
| 9 | Selftest only covered depth-1 lineage, no Postgres, no N/A share, no round trip | 7 new checks (see selftest) | `dataset/selftest.py` |
| + | `insert_many` not atomic | one transaction, rollback on error | `dataset/store.py` |
| + | NaN `achieved_value` scored as max reward (`min(1, nan) == 1`) | `Outcome`/`Objective` reject non-finite values and manipulation_rate outside [0,1] | `verifier/command.py` |
| + | `harvest=True` even with no `winning_scenario_id` | flag requires a row id | `verifier/service.py` |

Changed behaviour to be aware of: `compute_utility` now raises on an unknown
direction even when `target == 0`; `CanonicalRow` refuses a `skill_seed` with a
parent or a derived row without one; `sample()` can return fewer than `k` rows
if only capped counterfactuals remain.

---


## Part B — resolved (items 1-21)

| # | Bug | Fix | Where |
|---|-----|-----|-------|
| 1 | All three pods shared `inference_bus` and `cairn_net`, so any pod could reach any other | Each pod has its own internal links, `inference_a/b/c` and `cairn_a/b/c`. Only `coherence_vllm` and `cairn-server` join all three | `docker-compose.sidecar.yml` |
| 2 | `cairn_net` was not internal, which gave every pod internet egress | The dashboard port is on `cairn_ui`, which only `cairn-server` joins, bound to `127.0.0.1`. Pods join internal networks only. vLLM weights come from a `model-fetch` service (`--profile fetch`), and vLLM runs offline | same |
| 3 | Every pod mounted all three ring keys and all three prompts | Compose `secrets:` give each pod only its 2 keys. Each pod mounts only its own prompt | same |
| — | Nothing checked the topology | `scripts/check_isolation.py`: static checks plus an optional `--runtime` probe. Result: 17 failures on the old file, `ISOLATION OK` on the new one | `scripts/` |
| 4 | Replay state was lost on restart, and the timestamp was never checked | Sender seq = `max(seq+1, now_ms)`. The receiver keeps a cache of seen HMACs and enforces a ±30 s window (`RING_MAX_SKEW_MS`) | `ring/daemon.py`, `ring/config.py` |
| 5 | Decoded vectors were never validated | The ring drops a packet when `vector_dim`, `len(z)` and `cfg.dim` differ, when values are NaN/Inf, when the transform output is non-finite, or when the frame doesn't decode | `ring/daemon.py` |
| 6 | The ring selftest couldn't run (protobuf gencode 7.35.1 needs Python ≥ 3.10) | `protobuf>=7.35.1` is pinned. The selftest runs in `python:3.11-slim` and covers the new drop and restart cases | `requirements.pod.txt`, `ring/selftest.py` |
| 7 | The orchestrator bumped `argmax(reliability)` in every context it had ever seen | Each turn records `(agent, context_key, emotion)`. Only the cells whose recommendation was played move, by ρ × accuracy (up on agreement, down on breakdown). `select_emotion` returns `context_key` | `models/bayesian_multiagent.py` |
| 8 | The crisis phase was unreachable because nobody set `crisis_indicator` | Crisis triggers when ≥ 2 of the debtor's last 3 emotions are in {S,A,F,D}, or the gap widened twice in a row (`q_state.is_crisis`). Both the negotiator and the model detect it | `models/q_state.py`, `llm/negotiator_multiagent.py`, `models/bayesian_multiagent.py`, `models/llm_multiagent.py` |
| 9 | Temperature was clipped to [0.1, 1.0] | `vllm_client.clamp_temperature`: [0.1, 1.1], crisis ×0.7 | `models/bayesian_multiagent.py` |
| 10 | Q-learning wasn't the paper's 392-state agent, and in practice never learned | New `models/q_state.py`: state ⟨e_c, e_d, φ(4), g(2)⟩, Q ~ N(0, 0.01), α 0.1, γ 0.9, softmax τ 0.1, per-turn TD over the whole episode, R = 1 + clip(O_i) or −0.5. Used by both the EmoMAS RL agent and the `QLearningEmotionModel` baseline. **Both had never learned**: EmoMAS's needed a `context_history` the negotiator never returned, and the baseline's state was deleted by the negotiator's `reset()` before `update_model()` ran | `models/q_state.py`, `models/bayesian_multiagent.py`, `models/rl_agents.py` |
| 11 | Time extraction truncated values, treated 0 as "no offer", and converted minutes to 0 days | `llm/time_parse.py`: no truncation, `is not None` checks, scenario-native units, clock parsing. Applied to both negotiators | `llm/time_parse.py`, `llm/negotiator*.py` |
| 12 | Fixed `> 20` / `<= 5` thresholds were applied across days, minutes and hours | The gap category is gap vs target (> 25 %). Agreement tolerance is per unit (student 15 min). Applied to the coherence baseline too | `llm/time_parse.py`, `models/*` |
| 13 | `collection_rate` defaulted to a 30-day target | `time_parse.outcome_ratio(T, A)` uses the scenario's own unit | `models/bayesian_multiagent.py`, `models/llm_multiagent.py` |
| 14 | Utility direction (decision) | Kept `lower_is_better` for disaster and education, as in the appendix text | — |
| 15 | Education units (decision) | Bedtimes are minutes past **8 PM** everywhere: seeder (`metric_unit = minutes_past_8pm`), experiment preprocessing, prompts, extraction. The paper's 9 PM anchor makes the 8:30/8:45 PM targets negative. **Also fixed:** the preprocessing set student targets in hours while the prompts said minutes | `dataset/seeder.py`, `utils/preprocessing.py`, `llm/prompt_templates.py` |
| 16 | Healthcare missing column (decision) | Kept the `Surgeon_Availability_Reason = ""` fill | — |
| 17 | `pd.read_csv(on_bad_lines='skip')` silently dropped rows | The 4 CSVs were rewritten with proper quoting (`scripts/rewrite_benchmark_csvs.py`). Pandas now reads 100/100 rows of each; it read 44 healthcare, 95 disaster and 75 education before. `safe_read_csv` is defined once and no longer skips rows. The originals are in the tarball | `emomas/data/*.csv`, `utils/preprocessing.py` |
| 18 | The pod never touched its dataset | `pod_entry.open_dataset()` uses `PG_DSN` and applies the schema. With `--seed` or `SEED_DATASET=1` it seeds when the table is empty. `reward_sink()` is the verifier dispatch target | `pod_entry.py` |
| 19 | A duplicate command harvested twice | New `emomas_harvest_log(objective_id PK)` table, written in the same transaction as the rows (`commit_harvest`). A duplicate is skipped, or raises `DuplicateHarvest` and rolls back | `dataset/schema.py`, `dataset/store.py`, `dataset/harvester.py` |
| 20 | `sample()` loaded the whole table | The draw reads only `global_id, source_origin, evolution_epoch`, then fetches the k chosen rows. Same draws as before (the selftest numbers are unchanged) | `dataset/store.py` |
| 21 | The Postgres selftest had never run | Ran against `postgres:16`. The old code fails there (`integer out of range`); the new code passes, including the idempotent harvest | `dataset/selftest.py` |

### Found while fixing (also fixed)

- **Read transactions on Postgres were left "idle in transaction".** In a long-lived pod connection they held locks that blocked DDL; this hung the pod smoke test. Every loader read now ends its transaction (`store.py:_end_read`).
- **`rl_agents.py` couldn't import without torch** (`class DQNAgent(nn.Module)` raised a NameError). The DQN/PG models still require torch, but only when constructed.
- **The simple negotiator never passed `gap_size`, and never detected the debtor's emotion for Q-learning.** Both are passed now, since the 392-state key needs them.
- **`time_parse` read "90 minutes past 8 PM" as the clock time 8 PM.** It now checks the "minutes past" phrasing first.
- **`reset()` wiped `recent_successes` after every negotiation.** It is kept now.
- Targets are `float(...)` instead of `int(...)` in the experiment loops, so bedtime and minute targets keep their fractions.
- **Education `opponent_demand` held the raw clock text ("2:00 AM"), not the target's unit.** It is stored as minutes past 8 PM now. Found by `scripts/audit_benchmark_csvs.py`.
- **`check_isolation.py --runtime` could not fail on cross-pod paths.** It only flagged forbidden connections that succeeded, and nothing listened on the probed ports. `scripts/phase5_verify.py` replaces it with stand-in listeners and positive controls; run against the old compose file, it fails.

### How to verify

`python scripts/phase5_verify.py` runs the Phase 5 suite: static and runtime isolation proof, utility-sign alignment, 392-state coverage. The LLM smoke test is skipped without `--llm`. The individual selftests:

```
python emomas/dataset/selftest.py          # + EMOMAS_TEST_PG_DSN for the Postgres check
python emomas/models/selftest_core.py      # EmoMAS core (run from emomas/ or anywhere)
python verifier/selftest.py
python scripts/check_isolation.py          # needs docker compose
# ring (needs Python >= 3.10):
docker run --rm -v "$PWD:/w" -w /w/emomas python:3.11-slim sh -c \
  "pip install -q numpy 'protobuf>=7.35.1' && python ring/selftest.py"
```

All of these pass: dataset (Python 3.9 with Postgres, and 3.7), core (3.9 and 3.11), verifier, isolation, ring (3.11). The pod's dataset wiring was also smoke-tested against Postgres: seed, re-seed no-op, harvest, duplicate delivery, misroute refused.

### Not done (needs things this PC doesn't have)

- **Phase-5 LLM smoke test: done.** It ran against local llama-server (Qwen2.5-7B-Instruct Q4_K_M) using `VLLM_ENDPOINT=http://127.0.0.1:8080/v1` and `python scripts/phase5_verify.py --llm`. It passes: real LLM dialog, 4 turns, ending in a breakdown (success rate 0%). That only proves the stack runs end to end; it says nothing about quality.
- **Outcome intake (pod → verifier) has no network path.** Objectives and outcomes still enter the verifier in process, so the `verifier` container starts, builds its routes and idles. The reward direction (verifier → pod) is done; see below.
- **Real pod images have not been run against the reward channel.** The runtime proof uses stand-in containers that bind with the real `bind_address` code. The selftest covers the protocol over real sockets. A full `docker compose up` with built pod images, the generated `reward_*` keys and Postgres has not been run.

### Done after this plan: verifier → pod reward channel

The design is in `proposals/reward_channel/DESIGN.md`, and CLAUDE.md §3.6 and §6b describe it.
- Each pod has a 2-member internal `reward_*_net` with the verifier. Each pod has its own HMAC key from `gen-ring-secrets.sh`.
- The pod side is `emomas/reward_channel.py`; the verifier side is `verifier/net_dispatch.py`.
- A frame is rejected for a bad MAC, the wrong node, a stale timestamp or a replayed nonce.
- The ring listener now binds only to its upstream in-link.
- Tests: `verifier/selftest.py` and `ring/selftest.py`, plus a static check in `check_isolation.py` and the runtime proof in `phase5_verify.py`.
- **`run_*` reporting code: fixed.** Summaries no longer default `creditor_target_days` to 30. They use the result's own target and utility direction (`time_parse.result_target` / `result_ratio`), and show `None` when a result has no target.
- **Results change.** The fixes to units, the CSVs and learning alter Table 1-style numbers, so re-run the experiments before comparing with the paper.
