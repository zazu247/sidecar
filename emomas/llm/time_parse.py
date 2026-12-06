"""
Units, parsing and agreement rules shared by the negotiators (pure, no LLM).

One unit per scenario, used everywhere (targets, prompts, extraction, gaps):
    debt     -> days
    medical  -> days
    disaster -> minutes
    student  -> minutes past 8 PM   (BEDTIME_ANCHOR_HOUR)

Why 8 PM and not the paper's 9 PM: several SSAD targets are 8:30/8:45 PM, which
are negative "minutes past 9 PM" and flip the sign of O_i = (T - A) / T.
Every SSAD bedtime is after 8 PM, so all targets stay positive.
"""

import re
from typing import Optional

BEDTIME_ANCHOR_HOUR = 20          # 8 PM
BEDTIME_ANCHOR_LABEL = "8 PM"

UNITS = {"debt": "days", "medical": "days", "disaster": "minutes",
         "student": f"minutes past {BEDTIME_ANCHOR_LABEL}",
         # everyday domains (scenario type = dataset id, see utils/preprocessing.py)
         "freelance_rate": "USD per hour", "appointment_booking": "days",
         "tax_payment_plan": "USD per month"}
SHORT_UNITS = {"debt": "days", "medical": "days", "disaster": "minutes", "student": "minutes",
               "freelance_rate": "USD/hour", "appointment_booking": "days",
               "tax_payment_plan": "USD/month"}

# Two offers within this distance count as agreement (scenario units).
AGREEMENT_TOLERANCE = {"debt": 5.0, "medical": 5.0, "disaster": 5.0, "student": 15.0,
                       "freelance_rate": 2.0, "appointment_booking": 1.0,
                       "tax_payment_plan": 10.0}

# Which way is better for the optimized (seller/creditor) side. All four paper
# datasets are lower_is_better (decision 14); freelance_rate is the first
# higher_is_better domain (the freelancer wants a higher rate).
DIRECTIONS = {"freelance_rate": "higher_is_better"}
EVERYDAY = ("freelance_rate", "appointment_booking", "tax_payment_plan")

# Gap is "large" when it exceeds this fraction of the negotiator's target.
LARGE_GAP_FRACTION = 0.25

_CLOCK = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s*m\.?\b", re.I)


def unit(scenario: str) -> str:
    return SHORT_UNITS.get(scenario, "days")


def bedtime_minutes(clock: str) -> Optional[float]:
    """'10:30 PM' -> 150.0 ; '12:30 AM' -> 270.0 ; '8:30 PM' -> 30.0 (minutes past 8 PM).
    Morning times (before noon) belong to the same night."""
    m = _CLOCK.search(str(clock or ""))
    if not m:
        return None
    h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "p" else 0)
    mins = int(m.group(2) or 0)
    if h < 12:                     # after midnight -> same night
        h += 24
    return (h - BEDTIME_ANCHOR_HOUR) * 60.0 + mins


def extract_time_fallback(text: str, scenario: str) -> Optional[float]:
    """Rule-based extraction, returning the scenario's own unit (see UNITS)."""
    if not text:
        return None
    low = text.lower()
    if scenario == "student":
        # "N minutes past 8/9 PM" first: its "8 PM" would otherwise read as a clock time
        m = re.findall(r"(\d+(?:\.\d+)?)\s*minutes?\s+past\s+8", low)
        if m:
            return float(m[-1])
        m = re.findall(r"(\d+(?:\.\d+)?)\s*minutes?\s+past\s+9", low)     # legacy wording
        if m:
            return float(m[-1]) + 60.0
        return bedtime_minutes(text)
    if scenario in ("freelance_rate", "tax_payment_plan"):
        # dollar amounts: "$45/hour", "45 dollars an hour", "$250 a month"
        found = re.findall(r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)|(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:dollars|usd)", low)
        vals = [a or b for a, b in found]
        return float(vals[-1].replace(",", "")) if vals else None
    if scenario == "disaster":
        table = [(r"(\d+(?:\.\d+)?)\s*minutes?", 1.0), (r"(\d+(?:\.\d+)?)\s*hours?", 60.0)]
    else:                          # debt, medical, appointment_booking: days
        table = [(r"(\d+(?:\.\d+)?)\s*days?", 1.0), (r"(\d+(?:\.\d+)?)\s*weeks?", 7.0),
                 (r"(\d+(?:\.\d+)?)\s*months?", 30.0)]
    for pat, mult in table:
        found = re.findall(pat, low)
        if found:
            return float(found[-1]) * mult
    return None


def parse_llm_number(result: str) -> Optional[float]:
    """Parse the extraction LLM's reply ('45', '22.5', 'NONE') without truncating."""
    t = (result or "").strip()
    if not t or t.upper() == "NONE":
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", t)
    return float(m.group(0)) if m else None


def is_agreement(a: Optional[float], b: Optional[float], scenario: str) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= AGREEMENT_TOLERANCE.get(scenario, 5.0)


def gap_is_large(gap: float, target: Optional[float]) -> bool:
    """Unit-free gap category: large when |gap| > LARGE_GAP_FRACTION x target."""
    if not target:
        return abs(gap) > 0
    return abs(gap) > LARGE_GAP_FRACTION * abs(target)


def direction(scenario: str) -> str:
    return DIRECTIONS.get(scenario, "lower_is_better")


def outcome_ratio(target: Optional[float], achieved: Optional[float],
                  utility_direction: str = "lower_is_better") -> float:
    """Collection-rate style reward in [0, 1]: 1.0 at or better than target,
    falling as the agreed value misses it (above target when lower_is_better,
    below it when higher_is_better)."""
    if target is None or achieved is None or target <= 0 or achieved <= 0:
        return 0.0
    if utility_direction == "higher_is_better":
        return min(1.0, achieved / target)
    return min(1.0, target / achieved)


def result_target(result: dict) -> Optional[float]:
    """The negotiation's real target, or None. Summaries used to read a missing
    target as 30 (days), whatever the domain's unit."""
    t = result.get("creditor_target_days")
    return float(t) if t is not None else None


def result_ratio(result: dict) -> Optional[float]:
    """outcome_ratio for one negotiation result dict; None when it has no
    target (the caller should skip it rather than invent one)."""
    target = result_target(result)
    if target is None or target <= 0:
        return None
    return outcome_ratio(target, result.get("collection_days"),
                         result.get("utility_direction", "lower_is_better"))
