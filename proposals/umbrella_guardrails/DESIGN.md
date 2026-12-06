# Umbrella & Guardrails Bayesian protocol in the dataset generator

Addi, 2026-12-06: "can we add it to the dataset generator? these bayesians to
the dataset?" The protocol is the Umbrella & Guardrails framework written as a
hierarchical Bayesian loop: an executive signal (E), an umbrella/gatekeeper
layer (U) and N autonomous workers. This change makes the pod's dataset
generator produce traces of that loop, so a separate executive orchestrator can
learn from or audit them.

## What runs

`emomas/dataset/umbrella.py` is the whole protocol, one function per stage, so
any stored number can be recomputed:

| Stage | Protocol | Code | Negotiation grounding |
|---|---|---|---|
| 1 | Truncated prior `P_valid(a) ∝ P(a)·I(a ∈ C_i)` | `masked_prior`, `Worker.guardrail_mask` | C_i = concession budget B_i, the clock (after the deadline only free moves), and a standing no-coercion rule |
| 2 | Bayesian CUSUM `L_t = max(0, L_{t-1} + ln BF_t)`, forward ψ at `L_t ≥ τ_shift` | `ShockAbsorber` | ψ ∈ [0,1] = priority on closing fast vs holding value; H0 = noise around ψ, H1 = ψ moved by ±δ |
| 3 | `θ̃ ~ P(θ|D)`, `a* = argmax U_i` over valid moves with `c(a) ≤ B_i` | `Worker.choose` | θ_a = chance the counterpart moves after move a, Beta(1,1) prior per move |
| 4 | `S = −ln P(o|a*,D)`, escalate at `S ≥ τ_esc` or a violation | `Worker.observe` | violation = clock out with no concession room left |
| 5 | `U = (1−λ)R_local + λR_global − γc(a)`; blameless update; tighten C_i at `KL ≥ τ_drift` | `aligned_utility`, `Worker.observe`, `umbrella_review` | R_local = θ·step, R_global = ψ·speed + (1−ψ)·value; tightening shrinks the remaining budget and may mask a move that rarely works, never `hold` |

Moves: `hold`, `ask_question`, `reframe`, `package_trade`, `small_concession`,
`large_concession`, and `pressure_deadline`, which is coercive and always
masked. It is in the move set so the traces show the guardrail doing its job.

Each worker gets one scenario from the pod's own `emomas_master_dataset`. Its
hidden θ comes from a fixed base profile, scaled by the scenario's difficulty
(how far the opponent's demand sits from the target) and jittered per scenario.
Everything is seeded, so one seed always gives the same trace.

Defaults (`ProtocolParams`): 24 ticks, λ 0.4, γ 0.1, τ_shift 6, τ_esc 1.6,
τ_drift 0.15, σ 0.15, δ 0.3, budget 5, deadline at 75% of the ticks. Over 150
seeded runs the shock absorber raised 1 false alarm and caught 101 of 101 real
shifts (asserted in the self-test). About 30% of workers close a deal, so the
traces carry plenty of failures and escalations to learn from.

## Where it lands

Two tables sit next to the master dataset in the same per-pod database. Both
are created by `apply_schema`, so pods get them automatically.

- `emomas_umbrella_episode`: one row per run, with the seed, params, scenario
  ids and summary counts (shifts, absorbed signals, escalations, tightenings,
  violations, deals).
- `emomas_umbrella_tick`: the umbrella's step at `worker = -1`, and each
  worker's step at `worker = i`. A worker row has a foreign key to the
  scenario's `global_id`. A CHECK keeps umbrella rows move-less.

The master dataset is not touched. There is no new `source_origin`, and
sampling, harvesting and reward math are unchanged.

## Export

`scripts/generate_umbrella_traces.py --export FILE` writes JSONL under the
schema `emomas.umbrella_trace/v1`: one object per episode with the umbrella
ticks and per-worker ticks nested. It holds numbers and move names, plus each
scenario's `global_id`, `dataset_id`, `utility_direction` and `metric_unit`. It
holds no scenario prose, character text or objective ids. The file stays on
the pod's own disk, and nothing here sends it anywhere.

## Consumer: MCP tool orchestrator

The export is meant to be read by the MCP tool orchestrator that pairs agents
with sidecar (CLAUDE.md §0). The orchestrator lives outside this repo. This change only writes the
plain, versioned JSONL file it reads, and adds no server, network link or
remote call (CLAUDE.md §0, §3).

## Not done (next steps if wanted)

- Feeding real match telemetry instead of the simulated counterpart. The
  character matches would supply o_t, and the verifier's objective changes
  would supply y_t.
- Using the traces to train anything. Today they are data only.
