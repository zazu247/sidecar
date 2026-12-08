# EmoMAS Sidecar — Defensive / Non-Offensive Build

## 0. Scope guardrail (read first — do not violate)
This project builds a **privacy-preserving, on-device multi-agent negotiation
reasoning system with observability**. It runs **no security tooling of any
kind**: no exploitation, no remote attack workers, no objective-queue attack
execution, no scanning.

The following are **permanently out of scope** and live under
`./_out_of_scope/` (parked, not wired):
- `artex/` — autonomous AI pentesting executor
- `strix/`, `hexstrike/` — remote exploit workers / offensive runners
- `pentagi` — not cloned

Do **not** reintroduce any of these, nor a remote-exploit dispatch bridge,
mTLS attack-worker partitioning, an `objective_verifier` that triggers
exploitation, or HexStrike/ARTEX "winning exploit path" harvesting. If a task
seems to require them, stop and ask the user — do not improvise them back in.

**Framework naming (Addi, 2026-12-06).** Wherever a design, prompt or doc
uses ARTEX as the *framework* that sidecar's agents pair with or report to,
use an **MCP tool orchestrator** instead: an external orchestrator that lives
outside this repo and reads what sidecar exports. The ARTEX mentions in the
guardrails above and in the isolation checks stay as they are: they name the
pentesting executor that remains out of scope.

The `cairn-dispatcher` (which mounts `/var/run/docker.sock` to launch agent
containers) stays **disabled**. Only `cairn-server` runs.

---

## 1. Plain-English overview
Three identical **negotiation-reasoning pods** (`node_a`, `node_b`, `node_c`)
each run the EmoMAS stack and differ only by **character prompt**, **skill
set**, and their **own private scenario/objective queue**.

- **Local brains, no remote hands.** Pods only plan, reason, and decide over
  negotiation scenarios. Nothing executes against any external target.
- **Vertical-open, horizontal-sealed.** A pod reads/controls everything inside
  *its own* pod; the three pods are blind to each other's DBs, prompts, logs,
  and datasets.
- **Vector-only ring.** Pods connect one-way (`A→B→C→A`) passing compact math
  vectors (`RingPacket`), never raw text, peer IDs, or objective IDs.
- **One-way dashboard.** `cairn-server` observes all pods; pods only write to
  it and never read peer state back (human `Hints` are the one pollable input).

---

## 2. Repository map (active)
- `./emomas/` — **EmoMAS** (Python, ACL 2026). Bayesian orchestrator over three
  specialist agents: game-theoretic, reinforcement-learning, psychological-
  coherence. Online emotional-strategy learning, no pre-training.
  - Entrypoint / driver: `emomas/experiments/run_all_datasets.py`
  - Models: `emomas/models/{bayesian_multiagent,gametheory_agents,rl_agents,coherence_agents,llm_multiagent}.py`
  - LLM + negotiators: `emomas/llm/{llm_wrapper,negotiator,negotiator_multiagent,prompt_templates}.py`
  - Benchmarks (negotiation): `emomas/data/*_scenarios.csv` (debt, healthcare,
    disaster response, education)
  - Config: copy `emomas/.env.example` → `emomas/.env`
  - Note: EmoMAS's design goal is **reducing** manipulation rate vs. single-agent
    baselines. Keep that framing; do not invert it.
- `./cairn/` — **Cairn** (Python FastAPI + UI). Use the **server only** for
  write/read observability of pod telemetry.
  - Server: `cairn/cairn/src/cairn/server/{app,db,models,services}.py`
  - Compose: `cairn/docker-compose.yaml` — run the `cairn-server` service;
    the `cairn-dispatcher` service stays disabled.

- `./verifier/` — **ObjectiveVerifier** (Python). External meta-orchestrator:
  three theme-matched negotiation objective queues, manipulation-discounted
  reward scoring, unicast `RewardAndScrapeCommand` to the owning node, in-process
  or over that node's own reward network (`net_dispatch.py`, §3.6). No remote
  workers, no exploit artifacts (see §6b).

### Scaffolded (empty, to be built)
- `./proto/ring.proto` — vector-ring message (see §5). *(stubs compiled to
  `emomas/ring/ring_pb2.py`.)*
- `./characters/<id>/` — swappable character library: `character.md`
  (standardized front matter + persona) and `notes/` (its RAG notes);
  `_TEMPLATE/` and `README.md` show how to add one (§6c).
- `./slots.yaml` — which character sits in which slot (`node_a/b/c`).
- `./mem_banks/<slot>/<character_id>/` — per-slot, per-character state
  (LightMem, RAG index, emotion model, wins).

---

## 3. Hard isolation rules
1. **Separate databases.** Three isolated Postgres containers
   (`postgres_a/b/c`) on three `internal: true` Docker networks
   (`pod_a_net`, `pod_b_net`, `pod_c_net`). No pod has a route or credentials
   to another pod's DB.
2. **Unidirectional ring.** Three 2-container `internal: true` networks
   (`ring_a_to_b`, `ring_b_to_c`, `ring_c_to_a`), each authenticated with a
   pairwise HMAC-SHA256 key. No raw text, peer IDs, or `objective_id` cross it.
3. **Stateless shared inference.** One shared vLLM container (`coherence_vllm`)
   reached over one `internal: true` link per pod (`inference_a/b/c`) — never a
   bus that all pods share. Zero session memory between requests. Model weights
   are pre-fetched into `hf_cache` (`--profile fetch`); vLLM runs offline.
   The optional `coherence_embed` (Qwen3-Embedding-0.6B on llama-server,
   `--profile embed`, CPU) sits on the same three links for the character RAG
   (§6c); it mounts no pod files and has no egress.
4. **Write-only Cairn.** Pods push telemetry to `cairn-server` tagged by
   `node_id` over per-pod internal links (`cairn_a/b/c`); the dashboard port is
   published from `cairn_ui`, which no pod joins. Only human `Hints` may be
   polled back into the local context vector `u_t`. `cairn-dispatcher` disabled.
   Check the whole topology with `python scripts/check_isolation.py`.
5. **No egress to attack infrastructure.** There is no `remote_egress` network
   and no attack-worker partitioning, because there are no attack workers.
6. **Push-only reward channel.** Each pod also joins one 2-member
   `internal: true` network shared only with the `verifier`
   (`reward_a_net`, `reward_b_net`, `reward_c_net`).
   - The verifier joins only these three networks: no DB, ring, inference or
     Cairn link, no published port, and it listens on nothing.
   - It pushes HMAC-signed `RewardAndScrapeCommand`s to the owning pod's :9200.
     Each pod has its own `reward_*` key, separate from the ring keys.
   - Listeners bind to their own link's address, never 0.0.0.0. The reward
     listener binds on the reward net; the ring listener binds on the link from
     its upstream peer (`RING_UPSTREAM_HOST`). So no other network can reach
     either port.
   - Design: `proposals/reward_channel/DESIGN.md`.

---

## 4. Compute split
- **CPU (per-node ×3):**
  - **Affect encoder:** `j-hartmann/emotion-english-distilroberta-base`
    (7 Ekman classes). Feed only short latest events/errors (≤512 tokens),
    never full graphs.
  - **Semantic encoder:** `Qwen3-Embedding-0.6B` (or `EmbeddingGemma 2` if RAM-
    constrained) to encode scenario digests into `u_t` and compute the
    operational gap `g_t = 1 − cos(z_in, z_obj)`.
  - **EmoMAS core:** 7×7 game-theory lookup, 392-state tabular Q-learning
    (`alpha=0.1, gamma=0.9`), Bayesian orchestrator, circular eligibility
    buffer, `RingPacket` math.
  - **Learning upgrades (off by default):** `q_state.LearningConfig` —
    per-turn step reward (potential-based gap closing minus line
    manipulation), Double Q-learning, and 4 gap tiers (784 states). They change
    the paper's maths, so every switch defaults OFF; turn them on per run with
    the `learning:` preset section (`experiments/presets/learning_upgrades.yaml`)
    or `EMOMAS_STEP_REWARD` / `EMOMAS_DOUBLE_Q` / `EMOMAS_GAP_TIERS`.
    *Check:* `python emomas/models/selftest_learning.py`.
  - **Character memory:** per-node LightMem backed by `./mem_banks/node_*/<character>` with
    time/turn-decay reranking (old memories fade, not deleted). Keep memory
    storage separate from EmoMAS policy weights.
- **GPU (1 shared stateless `coherence_vllm`):**
  - Model: `Qwen/Qwen3-8B-AWQ` (non-thinking template) or `Qwen/Qwen2-7B-Instruct`,
    `--max-model-len 8192`, `--gpu-memory-utilization 0.8`.
  - **Live role (delta-gated):** called only when `||Δz|| ≥ ε`, phase `φ_t`
    changes, or a new finding/pivot is logged. Returns grammar-constrained JSON
    for the 7×4 emotional-coherence matrix.
  - **Offline role:** scenario/skill distillation and winning-negotiation
    dataset synthesis (negotiation only — no exploit seeding).
  - Phase 4 (crisis/recovery): precision lock-in, temperature ×0.7; clamp final
    modulated temperatures to 0.1–1.1.

---

## 5. Vector ring (`proto/ring.proto`)
Split-slice concatenation inside `z_out_fp16` (e.g. 505 Qwen3-Embedding dims +
7 j-hartmann Ekman floats = 512; or 1017 + 7 = 1024). Do **not** add the two
encoders' hidden vectors element-wise. No raw text or IDs in any field.

---

## 6. Per-node evolving negotiation dataset
Each pod owns one isolated dataset as an `emomas_master_dataset` table in its
own `postgres_a/b/c` (JSONB), following the Unified Canonical Envelope:
- Fixed columns: `global_id`, `dataset_id`, `source_origin`
  (`skill_seed` | `scenario_win` | `win_counterfactual` | `scenario_near_miss` |
  `near_miss_counterfactual`; the old ARTEX `artex_win` was renamed to
  `scenario_win` and never reintroduced),
  `evolution_epoch`, `negotiator_role`, `opponent_role`, `target_value (T_i)`,
  `opponent_demand` (~8% "N/A" sentinels), `metric_unit`, `utility_direction`
  (`lower_is_better` | `higher_is_better`), `constant_anchor`,
  `state_calibration`, `risk_and_constraints`, `psychological_fields`
  (`objective_risk`, `emotional_trigger`, `compromise_lever`,
  `decision_dilemma`), `tension_archetype`, `domain_payload`.
  - These are **negotiation** constructs (debt/healthcare/disaster/education
    scenarios), consistent with EmoMAS. They are not applied to people as
    targets or to security engagements.
- **Utility formula (verify in Python):**
  `O_i = (T_i − A_i) / T_i` when `lower_is_better`;
  `O_i = (A_i − T_i) / T_i` when `higher_is_better`.
- **Seeding:** Stage-0 skill-to-scenario distillation from EmoMAS benchmarks.
  No HexStrike/ARTEX backward seeding.
- **Win-triggered evolution:** on a verified negotiation outcome, backward SQL
  traversal in `postgres_i` from the winning scenario node to extract the
  direct ancestor lineage; synthesize 1–2 `scenario_win` + 3–5
  `win_counterfactual` rows; dedupe via CPU embeddings (drop if cosine > 0.88);
  append. Epoch-weighted stratified sampling so synthetic rows never drown out
  empirical wins.
- **Near-miss mining (failure-mode mining; Addi, 2026-12-06).** A match that
  ends within 10% of a deal but is NOT a harvestable win is a *near-miss* — a
  hard negative. `harvest_near_miss_path` mirrors the win harvester: backward
  lineage, synthesize 1 `scenario_near_miss` + 2–4 `near_miss_counterfactual`
  rows, same cosine > 0.88 dedup, append at epoch + 1. A near-miss is never a
  win: `is_winning` stays 0 and the harvested-from row is not flagged. This
  corrects the dataset's survivorship bias (the "rejected" side of a future
  win/near-miss preference pair) and **changes no scoring math** — reward is
  still `R_obj = clip(O_i)·(1−m)` and a walk-away still earns zero. Sampling
  caps each synthetic stratum at its empirical parent's mass
  (`near_miss_counterfactual` ≤ `scenario_near_miss`, as
  `win_counterfactual` ≤ `scenario_win`).
- **Difficulty-tier curriculum (`emomas/dataset/curriculum.py`).** A policy over
  the situation card's existing `tier` field (1 = wide zone; 2 = narrower +
  secret; 3 = narrow + secrets + events — `emomas/character/cards.py`), not a
  second field. `CurriculumScheduler` advances the tier handed to
  `slot_queue(slot, cards, queues, tier=…)` (which filters the slot's draw pool;
  `pick_card` then indexes it) as competence grows (wins full credit,
  near-misses half) and demotes on a stall, with hysteresis. It is **step-driven,
  never lap-driven** (there is no lap 2 — Addi, 2026-12-06): it accumulates
  per-match outcomes. It orders which scenarios are presented and changes no
  paper math.

- **Umbrella & Guardrails Bayesian protocol traces (Addi, 2026-12-06;
  `emomas/dataset/umbrella.py`, `umbrella_store.py`).** A generator that runs
  the five-stage protocol (executive signal → umbrella → N workers) over this
  pod's own scenarios and stores every tick beside the master dataset, in
  `emomas_umbrella_episode` and `emomas_umbrella_tick` (FK to `global_id`):
  1. guardrail mask = truncated prior `P_valid(a) ∝ P(a)·I(a ∈ C_i)`; C_i is the
     scenario's concession budget B_i, its clock, and a standing **no-coercion**
     rule (the coercive move is always masked; EmoMAS reduces manipulation, §2);
  2. shock absorber = Bayesian CUSUM `L_t = max(0, L_{t-1} + ln BF_t)`, ψ
     forwarded only at `L_t ≥ τ_shift`, then reset;
  3. Thompson sampling over per-move Beta posteriors, argmax of the aligned
     utility `U = (1−λ)R_local + λR_global − γc(a)` within C_i and B_i;
  4. surprisal `S = −ln P(o | a, D)` escalates at `S ≥ τ_esc` or a guardrail
     violation;
  5. blameless Beta update; on an escalation with `KL(post ‖ prior) ≥ τ_drift`
     the umbrella tightens C_i (shrinks B_i, may mask the move; never the safe
     `hold`), never overrides the worker's choice.
  It changes no master-dataset row, origin, sampling or scoring math.
  `scripts/generate_umbrella_traces.py` generates and exports JSONL
  (`emomas.umbrella_trace/v1`: numbers and move names only, no scenario text or
  ids beyond `global_id`). The export is a local file meant for the external
  MCP tool orchestrator (§0) to read. Design:
  `proposals/umbrella_guardrails/DESIGN.md`.
  *Check:* `python emomas/dataset/selftest_umbrella.py`.

---

## 6b. Reward-gated learning — `./verifier/` (negotiation only)
An external `ObjectiveVerifier` runs outside the three pods and holds three
**theme-matched negotiation objective queues** (`node_a`/`b`/`c`) over the
EmoMAS benchmarks (debt / healthcare / disaster / education).
- A node pulls and completes **only its own** objectives; a cross-node pull or
  completion is rejected (`CrossNodeError`).
- On completion the verifier scores the outcome with the §6 utility formula and
  the **manipulation discount** `R_obj = clip(O_i,-1,1) · (1 − manipulation_rate)`
  — more manipulation yields less reward — and a walk-away earns zero.
- It then emits a `RewardAndScrapeCommand` **unicast to the owning node only**;
  the other two nodes are never signalled and never paused. "Scrape" = that
  node harvesting the winning path from its **own** dataset (§6), never anything
  external.
- The command also carries a `near_miss` flag (and `near_miss_scenario_id`):
  an outcome that is not a win but ended within 10% of a deal
  (`verifier/scoring.classify_near_miss`). The node then runs its own near-miss
  harvest (§6) instead of a win harvest. `harvest` and `near_miss` are mutually
  exclusive (a win needs reward > 0, a near-miss needs reward ≤ 0), and the
  near-miss classification feeds harvesting only — it never changes the reward.
- **Transport.** In-process callables remain the default and the test path. In
  the stack, `NetworkDispatcher` (`verifier/net_dispatch.py`) delivers over the
  owning pod's `reward_*_net` (§3.6) to `emomas/reward_channel.py`.
  - The pod's listener accepts a command only if all of these hold: the MAC is
    valid under its own key; the frame and the command are both addressed to its
    own node id; the timestamp is within ±30 s; the nonce is unseen.
  - Outcome intake (pod → verifier) is not wired yet.
- **Forbidden:** verifying exploit artifacts, dispatching to remote workers, or
  any queue of attack objectives. This component is negotiation-scoring only.

---

## 6c. Character matches — `emomas/character/` (Stage 1, host)
Design: `proposals/character_dialogue/DESIGN.md` and (v2)
`proposals/situation_cards/DESIGN.md`. The characters negotiate a situation
card turn by turn (`scripts/run_character_match.py`; who speaks when in
`emomas/character/schedule.py`). The old debt CSV path stays behind
`--source debt` for the paper benchmark (always pairwise).
- **Schedule rule: the ring (Addi, 2026-12-07; replaces the three-match
  round of 2026-12-05/06).** One round = ONE situation with THREE sides; the
  speaker rotates C→B→A→C every turn, and each speaker runs the full turn
  pipeline (own read of the others' lines, own emotion choice, own notes, one
  stateless call). `schedule.MODE = "ring"`, `schedule.RING = (node_c,
  node_b, node_a)`: the first slot opens, plays the card's `opener` side and
  draws the round's three-sided card from its own queue; the second plays
  `responder`, the third `third`. More rounds are the same ring on new cards,
  never a replay; no lap 2, no role swaps. grace sits in node_c so the ring
  starts with her. Engine: `emomas/character/ring_match.py`.
  - **Three-way rule.** One offer on the table (the latest package proposed,
    by whom, accepted by whom). `OFFER` replaces it and clears acceptances;
    re-offering the table package = accepting it; `ACCEPT` with nothing (or
    only one's own offer) on the table changes nothing. **Deal** = both other
    sides have accepted the offer on the table (no two-side deals). **WALK**
    by any side ends it for all three. **Clock** = the card's turns (a multiple
    of 3); `--max-turns` is rounded up to a multiple of 3. No deal = 0 for all.
  - **Scoring and learning per side, unchanged math:** each side's
    `R = clip(O_i)·(1−m)` from its own points table, reservation and lines;
    each side learns from its own R into its own files; characters' state
    persists across rounds and runs (§6c state, PR 8).
  - **Pairwise mode stays** (`--mode pairwise`, preset `cbacba`): one round =
    C→B, B→A, A→C (3 two-party matches on two-sided cards), first-named opens.
  - Overrides (`--mode/--ring/--pairs/--rounds/--swap/--card`) are for one-off
    runs only.
- **Situation cards** (`emomas/character/cards.py`, `card_match.py`,
  `emomas/data/cards/<family>/<id>.yaml`): a world, a package of 2 to 5 issues,
  and per side a private points table (best = 100), reservation (= `T_i`),
  brief, secret, walk-away and clock cost; a guaranteed deal zone and a tier.
  `A_i` = own points for the agreed package, so `O_i` and `R` are unchanged and
  a deal at the reservation scores 0, like walking. Each match draws the
  opener's next card from its own queue (`queues.yaml`; count in
  `mem_banks/<slot>/card_draws.json`). **Three-sided cards** (ring mode) add a
  `third` side with the same fields; the zone gives all three their
  reservation; the clock is 9, 12 or 15 turns; queues serve two- and
  three-sided cards apart (`slot_queue(..., parties=3)`, draws counted in
  `ring_draws.json`); skill cards stay two-sided. Moves: `OFFER: key=option; ...`,
  `OFFER: none`, `ACCEPT`, `WALK`. Characters may say anything (Addi).
  *Check:* `python scripts/validate_cards.py`.
- **HOAH situations (Addi, 2026-12-07; `emomas/hoah/`,
  `proposals/hoah/DESIGN.md`).** By default (`--source hoah`) each match asks
  the MCP tool **HOAH** for its situation instead of reading the library
  itself. HOAH is an MCP stdio server in this repo (`scripts/hoah_server.py`;
  in process unless `--hoah-cmd`). It takes an **emotional query** (the
  opener's register, disposition and preferred emotions, or `--hoah-query`)
  and returns either **speech** (the public situation in words + its card +
  its skills) or **low-coherency embedding packets** (505 + 7 split-slice fp16
  vectors, numbers only, mutual coherence ≤ 0.35). Ring rounds ask with
  `parties: 3` for a three-sided situation; a two-sided answer falls back to
  the library. Matches ask for speech;
  the returned card must pass `validate_card`, else the slot's next library
  card is played (`--hoah-strict` refuses). `--source cards` = library only.
  **Bayesian skill cards** (`--skill-cards`, off by default): each skill HOAH
  returns becomes a card kind with a Beta posterior in
  `mem_banks/<slot>/hoah/skills.json`; a share of matches (`--skill-mix`,
  0.34) plays the Thompson-chosen kind nearest a 0.5 deal rate, built on the
  new situation by adding the skill's lever as an issue; credit 1 / 0.5 / 0
  updates it. `--hoah-rows` writes those cards as `skill_seed` rows. No scoring
  math changes. **The loop over MCP:** the same server offers
  `run_character_loop` (calls `run_character_match.run`, same rules, background
  thread, `character_loop_status`) and verbose character logging
  (`character_log_configure` / `character_log_read`: whole generated text of
  all or chosen characters, `experiments/live/character_log.jsonl`).
  `scripts/hoah_call.py <tool> key=value` calls any tool from a terminal.
  *Check:* `python emomas/hoah/selftest.py`.
- **Slots vs characters.** The slot (`node_a/b/c` = `NODE_ID`) owns isolation,
  networks and keys. The character is swappable: `characters/<id>/character.md`
  (YAML front matter, schema `SCHEMA` in `character/character.py`, + persona
  body) and `characters/<id>/notes/*.md`. `slots.yaml` seats one character per
  slot; `--slot_a/--slot_b/--slot_c` override it for one run.
  `scripts/characters.py` lists / creates (`new`) / validates / seats
  (`assign`) / renders (`show`) characters. See `characters/README.md`.
- **Rendered prompt** = heading from `display_name` + body + Style
  (opening/concession) + Hard rules: the shared rules, written for the slot
  ("you cannot see nodes B or C"), then the character's own `hard_rules`. A
  character file cannot drop the shared rules (a `## Hard rules` section in the
  body is refused). `preferred/avoided_emotions` are recorded, not yet used.
- **State per slot AND character:** `mem_banks/<slot>/<character_id>/`
  (`state.json` owner, `rag/`, `emotion_model.json`, `wins.jsonl`), each stamped
  with slot, character_id and version. Swapped back into the same slot it
  resumes; in another slot it starts fresh; a version bump starts fresh; any
  owner mismatch raises `OwnershipError`.
- **Private reflection memory (Addi, 2026-12-07; `character/reflection.py`).**
  Each turn's private read (evaluation line + own emotion + own move) and a
  rule-made match reflection (outcome vs floor, reward, best offer shown, one
  lesson) go into the character's own LightMem at
  `mem_banks/<slot>/<character>/reflection/` (`lightmem.json`, `clock.json`,
  `reflections.jsonl`; owner-stamped, another owner's store is refused).
  Before each turn the top-k reflections from EARLIER matches are recalled
  (cosine × strength, reinforced) and appended to that side's private
  evaluation line; never relayed, not in the RAG index or dataset. Decay is
  in the character's own turns (half-life 90, `EMOMAS_REFLECTION_HALF_LIFE`).
  No extra model call and no scoring math change. Card and ring matches only
  (the debt benchmark path is untouched). On by default;
  `--no-reflection-memory` or `EMOMAS_REFLECTION_MEMORY=0` turns it off.
  *Check:* test 16 of `python emomas/character/selftest.py`.
- **Compose:** each pod mounts only `characters/<its character>` (read-only, at
  `/character`) and `mem_banks/<its slot>/<its character>` (at `/mem_bank`).
  After changing `slots.yaml` run `python scripts/apply_slots.py` (writes the
  gitignored `docker-compose.slots.yml`; use `-f docker-compose.sidecar.yml -f
  docker-compose.slots.yml`). `check_isolation.py` fails if a pod's mounts do
  not match `slots.yaml`, mount another slot's state or another character.
- **Stateless calls:** exactly one system message (character + retrieved notes
  + its role override) and one user message (role template + dialog so far).
- **Cache clearing** (`LLM_SERVER=llamacpp` only; vLLM untouched): every chat and
  embedding call sends `cache_prompt:false`, the chat reply must show
  `timings.cache_n == 0`, and afterwards every slot is erased and a second erase
  must find 0 tokens. Any failure raises `CacheClearError`. llama-server needs
  `--slot-save-path` (and `--no-cache-prompt --cache-ram 0`).
- **Manipulation (Bayesian):** `character/manipulation.py`, Beta(1,9) rate over
  naive-Bayes line posteriors, theta fitted offline from the scripted
  pressure/victim/threat vs vanilla debtors (`scripts/fit_manipulation_theta.py`)
  and frozen in `manipulation_theta.json`. The verifier uses it per side for
  `R = clip(O_i)·(1−m)`; each character privately reads its counterpart, and
  that read enters its orchestrator context (`opp_high`/`opp_low`). Each side's
  orchestrator learns from its own discounted R.
- Notes under `characters/*/notes/` are drafts for Addi to edit.
- *Check:* `python emomas/character/selftest.py` (mock llama-server; no models),
  `python scripts/characters.py validate` and `python scripts/validate_cards.py`.
- Stage 2 (two-way verifier relay between pods) was dropped by Addi on
  2026-12-05 and will not be built. Character matches stay on the host; the
  reward channel stays push-only (§3.6): pods receive rewards, never reply.

---

## 6d. Listening, operator messages and the task orchestrator (host)
Host-side tools around the three characters. None of them adds a link between
pods: the feed is one-way to the operator, messages land in one character's own
state folder, and the orchestrator (like the verifier) sits outside the pods.
- **Live feed** (`emomas/character/feed.py`): matches and the orchestrator
  append one JSON event per line to `experiments/live/feed.jsonl` (or
  `$SIDECAR_FEED`; gitignored): each turn's words, emotion, read of the other
  side and private evaluation line, plus match results, messages and
  orchestrator steps. No character reads it. `python scripts/listen.py` follows
  it (`--who`, `--thoughts`, `--replay N`, `--speak` for Windows voices).
- **Operator messages** (`emomas/character/inbox.py`, `scripts/message.py`): the
  human Hints channel of §3.4. A message goes to
  `mem_banks/<slot>/<character>/inbox.jsonl`; at the start of that character's
  next cycle (match or orchestrated task) it replies once (stateless call, to
  the feed and `delivered.jsonl`) and the message is added to its system message
  for that cycle only. Never relayed to another character.
- **Task orchestrator** (`emomas/orchestrator/`, `scripts/orchestrate.py`):
  splits any task into 3 parts (fixed categories in `planner.CATEGORIES`), gives
  each to one character by planner fit + a Thompson sample of its learned
  emowrap effect, then runs each part twice with the same agent and user
  message: with the emowrap (character prompt + its notes + its messages) and
  with a neutral system message. A blind judge scores both in both orders;
  effect = (with - without) / 10 goes to
  `mem_banks/<slot>/<character>/orchestrator_effects.jsonl` (owner-stamped) and
  a Gaussian posterior per category steers later assignments (Addi chose the
  paired baseline, 2026-12-06). Each character sees only the task and its own
  part; a neutral call merges the three answers. `run.reset_at_start` does not
  touch the effect ledgers.
  Measurement switches (PR 2 review; all off by default, `orchestrator/config.py`,
  `--preset orchestrator_measured`): neutral rewrite before judging, blindness
  check, A/A noise pairs and measured noise, samples per arm, and leaving out
  (or separately modelling) rows measured with operator messages or a fallback
  category. Ledger rows always record message/note counts, `finish_reason` per
  arm and UTC time. Inbox reads skip a half-written line; delivery takes a lock
  file so two runs cannot deliver one message twice.
- *Check:* `python emomas/orchestrator/selftest.py` and test 12 of
  `python emomas/character/selftest.py`.

---

## 7. Build & verification order (one phase at a time)
Do not advance until the current phase passes its check.
- **Phase 1 — Workspace & protobuf:** create `proto/ring.proto`, compile
  Python/Go stubs, scaffold `docker-compose.sidecar.yml` with the isolated
  networks (`pod_*_net`, `ring_*`, `inference_*`, `cairn_*`) and standalone
  `cairn-server`. *Check:* compose config validates; no `remote_egress`, no
  dispatcher, no attack-worker services present.
- **Phase 2 — Core seams:** add the `coherence_vllm` client (grammar-constrained
  7×4 JSON + temperature clamp) and the dual CPU encoders (j-hartmann +
  Qwen3-Embedding-0.6B) + LightMem decay wrapper to `emomas/`. *Check:*
  encoders load and return expected dims; vLLM client returns valid JSON.
- **Phase 3 — Ring daemon:** implement the async `RingPacket` daemon (HMAC per
  link, delta-gating). *Check:* a vector round-trips A→B→C→A; HMAC rejects a
  tampered packet; no text/ID fields populated.
- **Phase 3b — Verifier:** the `ObjectiveVerifier` (3 negotiation queues,
  manipulation-discounted reward, unicast `RewardAndScrapeCommand`). *Check:*
  utility signs, manipulation discount, per-node queue isolation, and
  unicast-to-owner-only all pass (`python verifier/selftest.py`). **Done.**
- **Phase 4 — Dataset & harvester:** `emomas/dataset/` — portable
  `emomas_master_dataset` schema (JSONB in Postgres, TEXT in the SQLite test),
  `UnifiedDatasetLoader`, CSV `seed_dataset`/`seed_all`, and the
  `harvest_winning_path` backward-traversal harvester (triggered by the
  verifier's `harvest` flag; the primary `scenario_win` is always kept, extras
  and counterfactuals are dedup-gated at cosine > 0.88). Includes
  `harvest_near_miss_path` (near-miss mining, §6) and the difficulty-tier
  `CurriculumScheduler` (`curriculum.py`, §6). *Check:* utility signs, seeding
  from the real CSVs, backward lineage, dedup, epoch-weighted stratified
  sampling, near-miss harvest + sampling cap, and curriculum tiers all pass
  (`python dataset/selftest.py`; verifier near-miss classification in
  `python verifier/selftest.py`). **Done.**
- **Phase 5 — Verification:** prove zero cross-node DB/network reachability;
  unit-test utility-sign alignment and 392-state Q-table coverage; run a
  1-scenario EmoMAS smoke test
  (`python experiments/run_all_datasets.py --model_type bayesian
  --dataset_type debt --scenarios 1 --iterations 1 --max_dialog_len 4`).
  *Check:* `python scripts/phase5_verify.py` (runtime isolation proof with
  stand-in containers on the real networks, utility-sign alignment, 392-state
  coverage; the LLM smoke test runs only with `--llm`). The runtime proof also
  covers the reward networks.
  - Open: verifier → own pod :9200.
  - Closed: verifier → pod ring port; pod → another pod's :9200; pod → verifier.
