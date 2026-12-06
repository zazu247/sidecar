# Everyday-task negotiation domains

Status: **wired in; 100 SYNTHETIC rows per domain in `emomas/data/`.**

- The seeder (`MAPPINGS`, optional), the verifier (`DATASETS`) and outcome replay
  (`verifier/replay.py`, `scripts/replay_recorded_outcomes.py`) know the three domains.
- The rows come from `scripts/generate_everyday_rows.py`: a seeded template generator.
  No language model was used. Every row has `Data_Origin = synthetic_template_v2`.
  - Outcome mix: 40 wins, 30 short of target, 30 walk-aways; 10 flagged as manipulated.
  - Generic descriptors only, no names.
  - v2: each row also has the principal's opening ask (`Freelancer_Opening_Ask_USD_per_hour`,
    `Requester_Opening_Ask_Days`, `Taxpayer_Opening_Offer_Monthly_Payment_USD`). The target lies
    between the two openings and the agreed value never goes past either side's opening.
    Levers, dilemmas, flexibility, risks and reasons come from each service's (or filer's) own
    set; project hours and appointment waits are capped per service.
    `python scripts/generate_everyday_rows.py --selftest` shows known-bad rows are rejected;
    `--check` re-checks the files in `emomas/data`.
- Validate any file with `python scripts/validate_domain_csvs.py [DIR [REVIEW_DIR]]`.
  It also writes `review_sample_<domain>.csv` here: 10 %, stratified by outcome, with columns for Reviewer_OK and Reviewer_Note.
- The 5-row hand-written samples in this folder are kept for the selftest.
- The experiment runner takes them: `python experiments/run_all_datasets.py --dataset_type freelance_rate`
  (or `appointment_booking`, `tax_payment_plan`; `all` still means the four paper datasets).
  - Preprocessing: `utils/preprocessing.py` (`EVERYDAY_SPECS`); prompts: `llm/prompt_templates.py`
    (`EVERYDAY_PROMPTS`); units, tolerance, direction: `llm/time_parse.py`.
  - The optimized (creditor/seller) side is the principal: freelancer, requester, taxpayer.
    The other side is the client, scheduler or tax agency. `freelance_rate` is `higher_is_better`.
  - The recorded Outcome / Agreed_Value are not shown to the negotiators.

Scope: these are benign negotiation scenarios in the EmoMAS sense (CLAUDE.md §2, §6):

- an agent negotiating a number for its principal;
- no security, exploit or attack content;
- nothing from ARTEX/HexStrike, which stay out of scope.

## 1. What the current 4 CSVs teach (audit summary)

Run `python scripts/audit_benchmark_csvs.py` for the full JSON.

| dataset | rows seeded | envelope-complete* | outcome recorded in the CSV | verified wins in the dataset |
|---|---|---|---|---|
| debt | 100 | 100 | none (scenario only) | 0 |
| healthcare | 99 | 99 | 40 hospital offer accepted · 17 agreed on the original wait (no gain) · 35 declined/waiting · 7 unclear | 0 |
| disaster | 99 | 98 | none (98/99 have ETA > survivor endurance) | 0 |
| education | 100 | 98 | none | 0 |

\*Envelope-complete means: target T_i > 0, an opponent demand in the same unit
(or the "N/A" sentinel), a utility direction, and all 4 psychological keys
filled.

**The CSVs teach scenarios, not wins.** Every seeded row is a `skill_seed` with
`is_winning = 0`. None records an agreed value A_i, so none can be scored with
O_i. Healthcare's `Decision_Point` is the only outcome-like column, and it has
no number. In this design, wins come only from live negotiations: the verifier
scores them and the owning pod harvests them as `scenario_win` and
`win_counterfactual` rows (§6b).

## 2. Proposed domains

All three map onto the existing envelope with no schema change.

| | freelance rate (side income) | appointment booking | tax payment plan |
|---|---|---|---|
| negotiator / opponent | freelancer / client | requester / scheduler | taxpayer / tax agency |
| T_i (`target_value`) | freelancer's target rate | days until the appointment the requester wants | monthly payment the taxpayer can afford |
| opponent demand | client's opening offer | scheduler's first offered slot (days) | agency's proposed monthly payment |
| `metric_unit` | usd_per_hour | days | usd_per_month |
| `utility_direction` | **higher_is_better** | lower_is_better | lower_is_better |
| `constant_anchor` | Service | Provider_Type | Balance_Owed_USD |
| `tension_archetype` | Client_Type | Service | Filer_Type |
| `state_calibration` | Project_Hours | Flexibility | Balance_Owed_USD |
| `risk_and_constraints` | Client_Budget_Note | Reason_For_Visit | Filing_Status_Note |

Freelance rate is the first `higher_is_better` domain, so it also exercises the
other branch of O_i, which no current benchmark does.

Every domain also has these shared columns:

- psych keys: `Emotional_Trigger`, `Objective_Risk`, `Compromise_Lever`, `Decision_Dilemma`;
- one recorded outcome: `Outcome` (agreement | walk_away), `Agreed_Value` (A_i, blank on walk-away), `Manipulation_Flag`.

The tax domain is about negotiating a lawful installment plan. Filing the
return is a task, not a negotiation, so it appears only as context
(`Filing_Status_Note`).

## 3. How wins enter the dataset (keeps the reward gate)

The recorded outcomes are **not** inserted as `scenario_win` directly; that
would bypass the verifier. Each row would be:

1. seeded as a `skill_seed` scenario, like the current benchmarks;
2. replayed through the verifier as Objective(T_i, direction) + Outcome(A_i, manipulation_rate). That gives R_obj = clip(O_i) · (1 − m);
3. harvested by the owning pod only when it is an agreement **and** R_obj > 0. This is the same rule live negotiations follow, with the same lineage, dedup and epoch weighting.

So "teaching wins" means real verified wins plus counterfactuals around them.
Walk-aways and below-target agreements stay in the data as plain scenarios.

In the samples:

| domain | wins (agreement with O_i > 0) | not wins |
|---|---|---|
| freelance rate | 2 | 3 |
| appointment booking | 2 | 3 |
| tax payment plan | 1 | 4 |

## 4. Size, generation, validation (for approval)

- **Rows:** 100 per domain, matching the current benchmarks.
  - Target outcome mix: about 40 % wins, 30 % below-target agreements, 30 % walk-aways.
  - This keeps the harvester from seeing only successes.
- **Generation:** offline `coherence_vllm` synthesis at temperature 0.7, one domain at a time, constrained to this header. Optionally, a person writes or edits the first 20 rows as a style anchor.
- **Validation, before any row is used:**
  - written with `csv.writer` and strict `pd.read_csv` succeeds (no repair step);
  - numeric ranges: rates 15-200 USD/h; days 0-120; monthly payments 25-3000 USD, never above the balance;
  - utility sign: `scripts/phase5_verify.py` gains these domains;
  - duplicates dropped at cosine > 0.88;
  - no real people, businesses or agencies by name;
  - a person reviews 10 % of rows, including every walk-away.
- **Wiring, only after approval:**
  - add three `MAPPINGS` entries (sketch below);
  - extend `verifier.command.DATASETS`;
  - add the outcome replay step from section 3.

```python
"freelance_rate": dict(
    file="freelance_rate_scenarios.csv", negotiator="freelancer", opponent="client",
    target_col="Freelancer_Target_Rate_USD_per_hour", target_kind="number",
    demand_col="Client_Opening_Offer_USD_per_hour", metric_unit="usd_per_hour",
    utility_direction="higher_is_better", anchor_col="Service", archetype_col="Client_Type",
    psych=dict(emotional_trigger="Emotional_Trigger", objective_risk="Objective_Risk",
               compromise_lever="Compromise_Lever", decision_dilemma="Decision_Dilemma"),
    payload_cols=["Service", "Client_Type"],
    state=dict(project_hours=("Project_Hours", "number")),
    risk=dict(client_budget_note=("Client_Budget_Note", "text")),
    checks={"Case_ID": "number", "Freelancer_Target_Rate_USD_per_hour": "number",
            "Client_Opening_Offer_USD_per_hour": "number"},
),
# appointment_booking and tax_payment_plan follow the same pattern (table above).
```

## Files

- `freelance_rate_scenarios.csv`, `appointment_booking_scenarios.csv`, `tax_payment_plan_scenarios.csv`: 5 fictional rows each.
- `make_samples.py`: writes the samples and checks them. Each row must have the full column count, numeric targets and demands, A_i present exactly on agreements, and O_i scored with `dataset.utility`.
