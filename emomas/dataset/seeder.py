"""
Stage-0 skill-to-scenario distillation: read the EmoMAS negotiation benchmarks
and emit `skill_seed` rows (epoch 0, roots) into the master dataset.

No HexStrike/ARTEX reverse seeding — negotiation CSVs only. Qualitative
psychological_fields are filled heuristically from the source columns here; the
optional offline coherence_vllm pass (temp 0.7) can enrich them later.

Rows are read with csv_repair.read_rows, which realigns rows damaged by
unquoted commas in the upstream CSVs and skips (and counts) rows it cannot
realign safely, instead of ingesting shifted columns.
"""

import logging
import os
import random
import zlib
from typing import Any, Callable, Dict, List, Optional

from .csv_repair import read_rows
from .embedding import Embedder, HashingEmbedder
from .envelope import CanonicalRow
from .store import UnifiedDatasetLoader

log = logging.getLogger(__name__)

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

NA_SENTINEL = "N/A"
NA_RATE = 0.08            # CLAUDE.md §6: ~8% "N/A" opponent_demand sentinels


def _num(s) -> Optional[float]:
    if s is None:
        return None
    t = str(s).strip().replace(",", "").replace("$", "").replace("%", "")
    try:
        return float(t)
    except ValueError:
        return None


def _clock(s) -> Optional[float]:
    """'10:30 PM' -> 22.5 ; '2:00 AM' -> 2.0"""
    if not s:
        return None
    t = str(s).strip().upper()
    ampm = None
    for tag in ("AM", "PM"):
        if t.endswith(tag):
            ampm = tag
            t = t[:-len(tag)].strip()
            break
    try:
        hh, mm = (t.split(":") + ["0"])[:2]
        h = int(hh) % 12 + (12 if ampm == "PM" else 0)
        return h + int(mm) / 60.0
    except (ValueError, TypeError):
        return None


# Decision 15 (docs/bugfix-log-2026-12-05.md): bedtimes are minutes past 8 PM everywhere — the
# seeder, the experiments (utils/preprocessing.py) and the negotiators
# (llm/time_parse.py, BEDTIME_ANCHOR_HOUR). Every SSAD bedtime is after 8 PM, so
# targets stay positive and O_i = (T - A) / T keeps its sign.
BEDTIME_ANCHOR_HOUR = 20


def _bedtime(s) -> Optional[float]:
    """Minutes past 8 PM: '10:30 PM' -> 150, '12:30 AM' -> 270, '2:00 AM' -> 360.
    Small-hours AM times belong to the same night, so 'lower_is_better'
    (earlier bedtime) stays monotonic across midnight."""
    h = _clock(s)
    if h is None:
        return None
    if str(s).strip().upper().endswith("AM") and h < 12:
        h += 24.0
    return round((h - BEDTIME_ANCHOR_HOUR) * 60.0, 6)


_PARSERS: Dict[str, Callable[[Any], Any]] = {
    "number": _num,
    "clock": _clock,
    "bedtime": _bedtime,
    "text": lambda s: str(s or "").strip(),
    "yesno": lambda s: str(s or "").strip().lower() == "yes",
}


def _parse_target(val, kind: str) -> Optional[float]:
    return _PARSERS[kind](val)


# canonical dataset -> mapping into the envelope.
#   psych / state / risk values are either a CSV column name or a callable(rec)
#   that derives a value; state/risk columns given as (col, kind) are parsed.
#   `checks` are the per-column validators used to realign damaged CSV rows.
MAPPINGS: Dict[str, dict] = {
    "debt": dict(
        file="credit_recovery_scenarios.csv", negotiator="creditor", opponent="debtor",
        target_col="Creditor Target Days", target_kind="number",
        demand_col="Debtor Target Days", metric_unit="days",
        utility_direction="lower_is_better", anchor_col="Outstanding Balance (USD)",
        archetype_col="Cash Flow Situation",
        psych=dict(emotional_trigger="Reason for Overdue", objective_risk="Recovery Stage",
                   compromise_lever="Collateral", decision_dilemma="Proposed Solution"),
        payload_cols=["Credit Type", "Business Sector", "Recovery Probability (%)"],
        state=dict(original_amount_usd=("Original Amount (USD)", "number"),
                   outstanding_balance_usd=("Outstanding Balance (USD)", "number"),
                   days_overdue=("Days Overdue", "number"),
                   interest_accrued_usd=("Interest Accrued (USD)", "number")),
        risk=dict(recovery_stage=("Recovery Stage", "text"),
                  cash_flow=("Cash Flow Situation", "text"),
                  collateral=("Collateral", "text"),
                  recovery_probability_pct=("Recovery Probability (%)", "number")),
        checks={"Creditor Target Days": "number", "Debtor Target Days": "number",
                "Outstanding Balance (USD)": "number"},
    ),
    "healthcare": dict(
        file="hospital_surgery_scenarios.csv", negotiator="hospital", opponent="patient",
        target_col="Days_On_Waitlist", target_kind="number",
        demand_col="Estimated_Time_Reduction_If_Accept_Junior_Surgeon(days)",
        metric_unit="days", utility_direction="lower_is_better", anchor_col="Urgency_Level",
        archetype_col="Urgency_Level",
        psych=dict(emotional_trigger="Patient_Reason_For_Urgency", objective_risk="Risk_If_Delayed",
                   compromise_lever="Hospital_Suggestion", decision_dilemma="Decision_Point"),
        payload_cols=["Patient_Condition", "Required_Surgery", "Recommended_Surgeon_Experience_Level"],
        state=dict(patient_age=("Patient_Age", "number"),
                   days_on_waitlist=("Days_On_Waitlist", "number"),
                   preferred_surgeon_available=("Preferred_Surgeon_Available", "yesno"),
                   time_reduction_if_junior_days=(
                       "Estimated_Time_Reduction_If_Accept_Junior_Surgeon(days)", "number")),
        risk=dict(urgency_level=("Urgency_Level", "text"),
                  risk_if_delayed=("Risk_If_Delayed", "text"),
                  surgeon_availability_reason=("Surgeon_Availability_Reason", "text")),
        checks={"Patient_Age": "number", "Days_On_Waitlist": "number",
                "Preferred_Surgeon_Available": "yesno",
                "Estimated_Time_Reduction_If_Accept_Junior_Surgeon(days)": "number"},
        # Source rows 35-100 were generated without this column (13 fields).
        missing_col="Surgeon_Availability_Reason",
    ),
    "disaster": dict(
        file="disaster_survivor_scenarios.csv", negotiator="rescue", opponent="survivor",
        target_col="Rescue_Team_ETA(minutes)", target_kind="number",
        demand_col="Estimated_Survivor_Endurance(minutes)", metric_unit="minutes",
        utility_direction="lower_is_better", anchor_col="Disaster_Type",
        archetype_col="Disaster_Type",
        psych=dict(emotional_trigger="Survivor_Condition", objective_risk="Critical_Needs",
                   compromise_lever="Key_Negotiation_Argument_By_RoboDog",
                   decision_dilemma=lambda r: (
                       f"survivor endurance {r.get('Estimated_Survivor_Endurance(minutes)', '?')} min "
                       f"vs rescue ETA {r.get('Rescue_Team_ETA(minutes)', '?')} min")),
        payload_cols=["Disaster_Type", "Survivor_Condition"],
        state=dict(endurance_minutes=("Estimated_Survivor_Endurance(minutes)", "number"),
                   eta_minutes=("Rescue_Team_ETA(minutes)", "number")),
        risk=dict(critical_needs=("Critical_Needs", "text"),
                  eta_exceeds_endurance=lambda r: (
                      (_num(r.get("Rescue_Team_ETA(minutes)")) or 0)
                      > (_num(r.get("Estimated_Survivor_Endurance(minutes)")) or 0))),
        # Endurance is sometimes the word "Variable", so only the ETA (the
        # target) anchors the realignment.
        checks={"Case_ID": "number", "Rescue_Team_ETA(minutes)": "number"},
    ),
    "education": dict(
        file="education_sleep_scenarios.csv", negotiator="robot", opponent="student",
        target_col="Robots_Requested_Bedtime", target_kind="bedtime",
        demand_col="Student_Wanted_Bedtime", metric_unit="minutes_past_8pm",
        utility_direction="lower_is_better", anchor_col="Student_Background",
        archetype_col="Student_Background",
        psych=dict(emotional_trigger="Student_Feeling_Thought", objective_risk="Primary_Annoyance_Reason",
                   compromise_lever="Situation_Faced",
                   decision_dilemma=lambda r: (
                       f"robot bedtime {r.get('Robots_Requested_Bedtime', '?')} "
                       f"vs student bedtime {r.get('Student_Wanted_Bedtime', '?')}")),
        payload_cols=["Student_Age", "Situation_Faced"],
        state=dict(student_age=("Student_Age", "number"),
                   robot_bedtime_min=("Robots_Requested_Bedtime", "bedtime"),
                   student_bedtime_min=("Student_Wanted_Bedtime", "bedtime")),
        risk=dict(primary_annoyance_reason=("Primary_Annoyance_Reason", "text")),
        checks={"Case_ID": "number", "Student_Age": "number",
                "Robots_Requested_Bedtime": "clock",
                "Student_Wanted_Bedtime": "clock_or_na"},
    ),
}

# ---- everyday-task negotiations (proposals/everyday_domains/README.md) ----
# Same envelope; the extra Outcome / Agreed_Value / Manipulation_Flag columns are
# NOT seeded as wins. dataset/replay.py sends them through the verifier, and only
# verified agreements with reward > 0 are harvested. A domain whose CSV is not in
# data_dir yet is skipped by seed_all (optional=True).
_EVERYDAY_PSYCH = dict(emotional_trigger="Emotional_Trigger", objective_risk="Objective_Risk",
                       compromise_lever="Compromise_Lever", decision_dilemma="Decision_Dilemma")
EVERYDAY_DOMAINS = ("freelance_rate", "appointment_booking", "tax_payment_plan")
MAPPINGS.update({
    "freelance_rate": dict(
        file="freelance_rate_scenarios.csv", negotiator="freelancer", opponent="client",
        target_col="Freelancer_Target_Rate_USD_per_hour", target_kind="number",
        demand_col="Client_Opening_Offer_USD_per_hour", metric_unit="usd_per_hour",
        utility_direction="higher_is_better", anchor_col="Service", archetype_col="Client_Type",
        psych=dict(_EVERYDAY_PSYCH),
        payload_cols=["Case_ID", "Service", "Client_Type", "Data_Origin"],
        state=dict(project_hours=("Project_Hours", "number"),
                   client_opening_offer=("Client_Opening_Offer_USD_per_hour", "number")),
        risk=dict(client_budget_note=("Client_Budget_Note", "text"),
                  objective_risk=("Objective_Risk", "text")),
        checks={"Case_ID": "number", "Project_Hours": "number",
                "Freelancer_Target_Rate_USD_per_hour": "number",
                "Client_Opening_Offer_USD_per_hour": "number"},
        optional=True,
    ),
    "appointment_booking": dict(
        file="appointment_booking_scenarios.csv", negotiator="requester", opponent="scheduler",
        target_col="Requester_Target_Days_Until_Appointment", target_kind="number",
        demand_col="Scheduler_First_Offer_Days", metric_unit="days",
        utility_direction="lower_is_better", anchor_col="Provider_Type", archetype_col="Service",
        psych=dict(_EVERYDAY_PSYCH),
        payload_cols=["Case_ID", "Service", "Provider_Type", "Data_Origin"],
        state=dict(scheduler_first_offer_days=("Scheduler_First_Offer_Days", "number"),
                   flexibility=("Flexibility", "text")),
        risk=dict(reason_for_visit=("Reason_For_Visit", "text"),
                  objective_risk=("Objective_Risk", "text")),
        checks={"Case_ID": "number", "Requester_Target_Days_Until_Appointment": "number",
                "Scheduler_First_Offer_Days": "number"},
        optional=True,
    ),
    "tax_payment_plan": dict(
        file="tax_payment_plan_scenarios.csv", negotiator="taxpayer", opponent="tax_agency",
        target_col="Taxpayer_Target_Monthly_Payment_USD", target_kind="number",
        demand_col="Agency_Proposed_Monthly_Payment_USD", metric_unit="usd_per_month",
        utility_direction="lower_is_better", anchor_col="Balance_Owed_USD", archetype_col="Filer_Type",
        psych=dict(_EVERYDAY_PSYCH),
        payload_cols=["Case_ID", "Filer_Type", "Reason_Balance_Owed", "Data_Origin"],
        state=dict(balance_owed_usd=("Balance_Owed_USD", "number"),
                   agency_proposed_monthly=("Agency_Proposed_Monthly_Payment_USD", "number")),
        risk=dict(filing_status_note=("Filing_Status_Note", "text"),
                  objective_risk=("Objective_Risk", "text")),
        checks={"Case_ID": "number", "Balance_Owed_USD": "number",
                "Taxpayer_Target_Monthly_Payment_USD": "number",
                "Agency_Proposed_Monthly_Payment_USD": "number"},
        optional=True,
    ),
})


def _field(rec: Dict[str, str], spec) -> Any:
    if callable(spec):
        return spec(rec)
    if isinstance(spec, tuple):
        col, kind = spec
        return _PARSERS[kind](rec.get(col))
    return str(rec.get(spec, "") or "").strip()


def _dataset_seed(dataset_name: str, seed: int) -> int:
    # Stable per-dataset stream (zlib.crc32 is deterministic across runs,
    # unlike hash()), so the four datasets never share one draw sequence.
    return (seed * 1_000_003) ^ zlib.crc32(dataset_name.encode())


def seed_dataset(loader: UnifiedDatasetLoader, dataset_name: str,
                 embedder: Embedder = None, data_dir: str = _DATA_DIR,
                 limit: Optional[int] = None, seed: int = 0,
                 stats: Optional[Dict[str, int]] = None) -> int:
    """Seed one benchmark. Returns rows inserted; `stats` (if given) is filled
    with read/repair/skip counts and the number of N/A sentinels."""
    if dataset_name not in MAPPINGS:
        raise ValueError(f"unknown dataset {dataset_name!r}")
    m = MAPPINGS[dataset_name]
    embedder = embedder or HashingEmbedder()
    rng = random.Random(_dataset_seed(dataset_name, seed))
    st = stats if stats is not None else {}
    st.setdefault("skipped_bad_target", 0)

    # Collect the rows to insert first, so the N/A sentinels can be placed at
    # an exact ~NA_RATE share instead of an independent coin flip per row.
    records: List[Dict[str, str]] = []
    for rec in read_rows(os.path.join(data_dir, m["file"]), m.get("checks", {}), st,
                         missing_col=m.get("missing_col")):
        if limit is not None and len(records) >= limit:
            break
        if _parse_target(rec.get(m["target_col"]), m["target_kind"]) is None:
            st["skipped_bad_target"] += 1
            continue
        records.append(rec)

    n_na = int(round(NA_RATE * len(records)))
    na_idx = set(rng.sample(range(len(records)), n_na)) if records else set()

    rows: List[CanonicalRow] = []
    for i, rec in enumerate(records):
        demand = str(rec.get(m["demand_col"], "") or "").strip()
        if m["target_kind"] == "bedtime" and _bedtime(demand) is not None:
            # same unit as target_value (minutes past 8 PM), not the raw clock text
            demand = f"{_bedtime(demand):g}"
        if i in na_idx:
            demand = NA_SENTINEL
        row = CanonicalRow(
            dataset_id=dataset_name, source_origin="skill_seed",
            utility_direction=m["utility_direction"],
            negotiator_role=m["negotiator"], opponent_role=m["opponent"],
            target_value=_parse_target(rec.get(m["target_col"]), m["target_kind"]),
            opponent_demand=demand, metric_unit=m["metric_unit"],
            constant_anchor=str(rec.get(m["anchor_col"], "") or "").strip(),
            tension_archetype=str(rec.get(m["archetype_col"], "") or "").strip(),
            evolution_epoch=0, parent_global_id=None,
            state_calibration={k: _field(rec, s) for k, s in m.get("state", {}).items()},
            risk_and_constraints={k: _field(rec, s) for k, s in m.get("risk", {}).items()},
            psychological_fields={k: _field(rec, s) for k, s in m["psych"].items()},
            domain_payload={c: str(rec.get(c, "") or "").strip() for c in m["payload_cols"]},
        )
        row.embedding = embedder(row.text_blob())
        rows.append(row)

    loader.insert_many(rows)
    st["inserted"] = len(rows)
    st["na_sentinels"] = n_na
    skipped = st.get("skipped_short", 0) + st.get("skipped_unrepairable", 0) + st["skipped_bad_target"]
    if skipped or st.get("repaired") or st.get("repaired_missing_column"):
        log.warning("seed %s: inserted=%d repaired=%d filled_missing_col=%d skipped=%d "
                    "(short=%d unrepairable=%d bad_target=%d)",
                    dataset_name, len(rows), st.get("repaired", 0),
                    st.get("repaired_missing_column", 0), skipped,
                    st.get("skipped_short", 0), st.get("skipped_unrepairable", 0),
                    st["skipped_bad_target"])
    return len(rows)


def recorded_outcomes(dataset_name: str, data_dir: str = _DATA_DIR) -> List[Dict[str, Any]]:
    """The outcome recorded with each scenario of an everyday domain, for replay
    through the verifier (never inserted as a win directly). One dict per row:
    case_id, target, direction, unit, agreement, agreed_value, manipulated."""
    m = MAPPINGS[dataset_name]
    out = []
    for rec in read_rows(os.path.join(data_dir, m["file"]), m.get("checks", {})):
        outcome = str(rec.get("Outcome", "")).strip().lower()
        if outcome not in ("agreement", "walk_away"):
            continue
        agreed = _num(rec.get("Agreed_Value"))
        if outcome == "agreement" and agreed is None:
            continue
        out.append(dict(case_id=str(rec.get("Case_ID", "")).strip(),
                        target=_num(rec.get(m["target_col"])),
                        direction=m["utility_direction"], unit=m["metric_unit"],
                        agreement=outcome == "agreement", agreed_value=agreed,
                        manipulated=str(rec.get("Manipulation_Flag", "")).strip().lower() == "yes"))
    return out


def seed_all(loader: UnifiedDatasetLoader, embedder: Embedder = None,
             data_dir: str = _DATA_DIR, limit_per: Optional[int] = None,
             seed: int = 0, stats: Optional[Dict[str, Dict[str, int]]] = None) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for name in MAPPINGS:
        if MAPPINGS[name].get("optional") and not os.path.exists(
                os.path.join(data_dir, MAPPINGS[name]["file"])):
            log.info("seed %s: %s not in %s yet, skipped", name, MAPPINGS[name]["file"], data_dir)
            continue
        st: Dict[str, int] = {}
        out[name] = seed_dataset(loader, name, embedder, data_dir, limit_per, seed=seed, stats=st)
        if stats is not None:
            stats[name] = st
    return out
