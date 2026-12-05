"""
Writes the three 5-row PROPOSAL samples (not wired into the seeder) and checks
them against the proposed mapping in README.md.

  python proposals/everyday_domains/make_samples.py

All names are fictional. Each row is a negotiation scenario plus one recorded
outcome, so it can be replayed through the verifier (see README, "How wins
enter the dataset").
"""

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "emomas"))
from dataset.utility import compute_utility  # noqa: E402

COMMON_TAIL = ["Emotional_Trigger", "Objective_Risk", "Compromise_Lever", "Decision_Dilemma",
               "Outcome", "Agreed_Value", "Manipulation_Flag"]

SAMPLES = {
    "freelance_rate_scenarios.csv": dict(
        direction="higher_is_better", target="Freelancer_Target_Rate_USD_per_hour",
        demand="Client_Opening_Offer_USD_per_hour",
        header=["Case_ID", "Service", "Client_Type", "Project_Hours",
                "Freelancer_Target_Rate_USD_per_hour", "Client_Opening_Offer_USD_per_hour",
                "Client_Budget_Note"] + COMMON_TAIL,
        rows=[
            [1, "Logo design", "Small bakery", 12, 55, 35, "Fixed budget of about $500",
             "Client says other designers charge less", "Undercharging sets a low anchor for future work",
             "Offer two revision rounds instead of three", "Rate vs. landing a repeat client",
             "agreement", 50, "no"],
            [2, "Bookkeeping catch-up", "Hair salon", 20, 45, 30, "Owner is stressed about a filing deadline",
             "Owner is anxious and short on time", "Scope creep if records are messier than described",
             "Weekly check-ins at the lower rate", "Faster start vs. full rate",
             "agreement", 46, "no"],
            [3, "Website copy", "Local gym", 8, 70, 40, "Marketing budget already spent this quarter",
             "Client frustrated by a previous writer", "Unpaid rewrites",
             "Deliver in two phases, pay per phase", "Lower rate now vs. walk away",
             "walk_away", None, "no"],
            [4, "Tutoring (algebra)", "Parent of a 9th grader", 10, 40, 35, "Wants a package discount",
             "Parent worried about a failing grade", "Cancellations without notice",
             "10-session prepaid package", "Small discount vs. guaranteed hours",
             "agreement", 38, "no"],
            [5, "Furniture assembly", "Apartment tenant", 3, 35, 25, "Moving out on Friday",
             "Tenant under time pressure", "Missing parts adds hours",
             "Flat fee with a parts caveat", "Flat fee vs. hourly",
             "agreement", 37, "no"],
        ]),
    "appointment_booking_scenarios.csv": dict(
        direction="lower_is_better", target="Requester_Target_Days_Until_Appointment",
        demand="Scheduler_First_Offer_Days",
        header=["Case_ID", "Service", "Provider_Type", "Reason_For_Visit",
                "Requester_Target_Days_Until_Appointment", "Scheduler_First_Offer_Days",
                "Flexibility"] + COMMON_TAIL,
        rows=[
            [1, "Dental cleaning + checkup", "Dental clinic", "Tooth sensitivity", 7, 28,
             "Any weekday morning", "Worry the pain gets worse", "Waiting turns a filling into a root canal",
             "Join the cancellation list", "Earlier slot vs. preferred hygienist",
             "agreement", 9, "no"],
            [2, "Car service (brakes)", "Auto repair shop", "Grinding noise when braking", 2, 6,
             "Can drop the car off overnight", "Safety fear", "Brake failure on the commute",
             "Overnight drop-off", "Sooner slot vs. loaner car",
             "agreement", 1, "no"],
            [3, "Passport photo + renewal help", "Print and ship store", "Trip in 5 weeks", 3, 10,
             "Lunch breaks only", "Stress about missing the trip", "Renewal not back in time",
             "Accept a different branch", "Nearby branch vs. sooner date",
             "agreement", 4, "no"],
            [4, "Haircut", "Barbershop", "Job interview on Thursday", 2, 5,
             "Evenings", "Wants to look prepared", "Rushed cut with a new barber",
             "Take any available barber", "Usual barber vs. date",
             "walk_away", None, "no"],
            [5, "Annual physical", "Primary care office", "Needs a form signed for work", 14, 45,
             "Telehealth is fine for part of it", "Frustration with long waits",
             "Form deadline is missed", "Telehealth for the form, in person later",
             "Split visit vs. one visit", "agreement", 12, "no"],
        ]),
    "tax_payment_plan_scenarios.csv": dict(
        direction="lower_is_better", target="Taxpayer_Target_Monthly_Payment_USD",
        demand="Agency_Proposed_Monthly_Payment_USD",
        header=["Case_ID", "Filer_Type", "Balance_Owed_USD", "Reason_Balance_Owed",
                "Taxpayer_Target_Monthly_Payment_USD", "Agency_Proposed_Monthly_Payment_USD",
                "Filing_Status_Note"] + COMMON_TAIL,
        rows=[
            [1, "Gig driver (self-employed)", 3200, "No estimated payments made", 150, 400,
             "Return filed on time", "Fear of penalties growing", "Default if the payment is too high",
             "Autopay from checking", "Lower payment vs. longer plan",
             "agreement", 180, "no"],
            [2, "Freelance designer", 1800, "Underestimated quarterly taxes", 100, 300,
             "Return filed 2 weeks late", "Embarrassed about the late filing", "Late-payment penalty",
             "Pay part up front", "Up-front payment vs. lower monthly",
             "agreement", 120, "no"],
            [3, "Retail employee with a side business", 950, "Withholding too low", 50, 160,
             "Return filed on time", "Worried about rent", "Plan cancelled after a missed payment",
             "Adjust W-4 withholding going forward", "Smaller payment vs. faster payoff",
             "agreement", 80, "no"],
            [4, "Rideshare + delivery", 5400, "Two 1099 incomes, no withholding", 200, 600,
             "Extension filed", "Overwhelmed by the paperwork", "Wage levy if ignored",
             "Hardship documentation", "Documented hardship vs. standard plan",
             "walk_away", None, "no"],
            [5, "Online seller", 2600, "Sales grew faster than expected", 220, 250,
             "Return filed on time", "Wants it settled quickly", "Cash flow in the slow season",
             "Higher payments in busy months", "Seasonal schedule vs. fixed",
             "agreement", 210, "no"],
        ]),
}


def main():
    errs = 0
    for fname, spec in SAMPLES.items():
        path = os.path.join(HERE, fname)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, quoting=csv.QUOTE_MINIMAL)
            w.writerow(spec["header"])
            for r in spec["rows"]:
                w.writerow(["" if v is None else v for v in r])
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        wins = fails = 0
        for r in rows:
            assert len(r) == len(spec["header"]) and None not in r, (fname, r)
            t = float(r[spec["target"]])
            float(r[spec["demand"]])
            if r["Outcome"] == "agreement":
                o = compute_utility(t, float(r["Agreed_Value"]), spec["direction"])
                wins += o > 0          # the verifier harvests only reward > 0
                fails += o <= 0
            else:
                assert r["Outcome"] == "walk_away" and r["Agreed_Value"] == ""
                fails += 1
        print(f"{fname}: {len(rows)} rows, {spec['direction']}, "
              f"win (agreement, O_i > 0) {wins}, not a win {fails}")
    return errs


if __name__ == "__main__":
    raise SystemExit(main())
