"""
Seeded template generator for the three everyday negotiation domains
(freelance_rate, appointment_booking, tax_payment_plan).

  python scripts/generate_everyday_rows.py [--out emomas/data] [--rows 100] [--seed 20261205]

SYNTHETIC DATA. No language model is used. Each row combines fictional
descriptors from the pools below with sampled numbers. Every row carries
Data_Origin = synthetic_template_v1, and the seeder keeps that label in
domain_payload. Rows are not real negotiations. Their recorded outcomes are claims that
scripts/replay_recorded_outcomes.py sends through the verifier. Nothing is
inserted as a win directly.

Outcome mix per file (exact, then shuffled): 40 % win (agreement strictly
better than target), 30 % short (agreement at or worse than target), 30 %
walk-away. About 10 % of rows are flagged as manipulated.
Generic descriptors only: no personal names and no real businesses or agencies.
Same seed gives the same files byte for byte.
"""

import argparse
import csv
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "emomas"))

from dataset.embedding import HashingEmbedder, cosine  # noqa: E402
from dataset.utility import compute_utility  # noqa: E402

ORIGIN = "synthetic_template_v1"
TAIL = ["Emotional_Trigger", "Objective_Risk", "Compromise_Lever", "Decision_Dilemma",
        "Outcome", "Agreed_Value", "Manipulation_Flag", "Data_Origin"]
NOT_EMBEDDED = ("Case_ID", "Outcome", "Agreed_Value", "Manipulation_Flag", "Data_Origin")
DEDUP = 0.88

# ---------------- freelance rate (higher_is_better) ----------------
FL_SERVICES = [  # (service, typical target-rate range USD/h)
    ("Logo design", (40, 90)), ("Bookkeeping catch-up", (35, 70)), ("Website copywriting", (45, 100)),
    ("Algebra tutoring", (25, 60)), ("Furniture assembly", (25, 50)), ("Wedding photography editing", (40, 85)),
    ("Spreadsheet cleanup", (30, 65)), ("Social media scheduling", (25, 55)), ("Résumé editing", (30, 70)),
    ("Dog walking route", (18, 30)), ("Garden cleanup", (22, 45)), ("Podcast audio editing", (35, 80)),
    ("Translation, Spanish to English", (35, 75)), ("Small app bug fixing", (60, 140)),
    ("Event setup crew", (20, 40)), ("Product photography", (45, 110)), ("Piano lessons", (30, 70)),
    ("Grant proposal proofreading", (40, 90)), ("Moving help, two people", (25, 55)),
    ("House painting, one room", (30, 60)), ("Data entry backlog", (18, 35)),
    ("Video captioning", (25, 50)), ("Menu redesign", (40, 85)), ("Closet organizing", (30, 60)),
]
FL_CLIENTS = ["Small bakery", "Hair salon", "Neighborhood gym", "Parent of a high schooler",
              "Apartment tenant", "Family-run hardware store", "Startup founder", "Community theater",
              "Food truck owner", "Retired couple", "Dental office manager", "Craft brewery",
              "Nonprofit volunteer lead", "Real estate agent", "Yoga studio", "Used bookshop",
              "Independent landlord", "Florist", "Wedding planner", "Coffee cart owner",
              "Local soccer league", "Bike repair shop", "Graduate student", "Pet groomer"]
FL_BUDGET = ["Fixed budget for the whole job", "Says another freelancer quoted less",
             "Budget resets next quarter", "Wants a package discount", "Paying from personal savings",
             "Has a grant that covers part of it", "Needs it done before a launch date",
             "Prefers paying per milestone", "Asked for a free trial task first",
             "Can pay more if the job is done quickly", "Expects ongoing monthly work",
             "Comparing three quotes", "Cash flow tight until month end", "Boss must approve anything above the opening offer"]
FL_TRIGGERS = ["Client says the work looks simple", "Client is anxious about a deadline",
               "Client was burned by a previous freelancer", "Client praises the portfolio then lowballs",
               "Client sounds rushed and impatient", "Client mentions a tight family budget",
               "Client is excited but vague about scope", "Client hints at lots of future work",
               "Client is skeptical of hourly billing", "Client apologizes for the low offer",
               "Client compares the rate to their own wage", "Client wants an answer today"]
FL_RISKS = ["Undercharging sets a low anchor for repeat work", "Scope creep if the files are messy",
            "Unpaid revision rounds", "Late payment after delivery", "Losing a referral source",
            "Hours run over the estimate", "Client cancels mid-project", "Burnout from a cheap rush job",
            "Weekend work eats into other clients", "Equipment wear not covered"]
FL_LEVERS = ["Fewer revision rounds at the lower rate", "Deposit up front, rest on delivery",
             "Prepaid package of hours", "Flat fee with a scope cap", "Rush fee for the deadline",
             "Discount in exchange for a testimonial", "Split into two paid phases",
             "Client supplies the materials", "Weekday-only schedule", "Monthly retainer",
             "Reuse of an existing template", "Rate review after the first month"]
FL_DILEMMAS = ["Rate vs. landing a repeat client", "Faster start vs. full rate",
               "Lower rate now vs. walking away", "Flat fee vs. hourly", "Portfolio piece vs. fair pay",
               "Steady retainer vs. higher one-off rate", "Discount vs. guaranteed hours",
               "Deposit vs. trust", "Weekend work vs. a premium", "Referral potential vs. margin"]


def gen_freelance(rng, kind):
    service, (lo, hi) = rng.choice(FL_SERVICES)
    target = rng.randint(lo, hi)
    offer = max(15, int(round(target * rng.uniform(0.55, 0.88))))
    if offer >= target - 1:
        offer = target - 2
    if kind == "win":
        agreed = min(200, target + max(1, int(round(target * rng.uniform(0.02, 0.15)))))
    elif kind == "short":
        agreed = rng.randint(offer, target)            # at target = no gain
    else:
        agreed = None
    row = [service, rng.choice(FL_CLIENTS), rng.randint(2, 60), target, offer, rng.choice(FL_BUDGET),
           rng.choice(FL_TRIGGERS), rng.choice(FL_RISKS), rng.choice(FL_LEVERS), rng.choice(FL_DILEMMAS)]
    return row, agreed


# ---------------- appointment booking (lower_is_better, days) ----------------
AP_SERVICES = [  # (service, provider type, reasons)
    ("Dental cleaning", "Dental clinic", ["Tooth sensitivity", "Overdue checkup", "Chipped filling"]),
    ("Brake inspection", "Auto repair shop", ["Grinding noise when braking", "Warning light on", "Road trip coming up"]),
    ("Haircut", "Barbershop", ["Job interview coming up", "Family photo day", "Grown out after a busy month"]),
    ("Annual physical", "Primary care office", ["Work form needs a signature", "Insurance renewal", "Routine checkup"]),
    ("Eye exam", "Optometry office", ["Blurry vision at night", "Broken glasses", "New prescription needed"]),
    ("Vet checkup", "Veterinary clinic", ["Dog limping", "Cat not eating well", "Vaccines due"]),
    ("Furnace tune-up", "Heating contractor", ["Cold snap forecast", "Strange smell from the vents", "Landlord requires it"]),
    ("Passport renewal photo", "Print and ship store", ["Trip in a few weeks", "Expired passport", "Visa paperwork"]),
    ("Phone screen repair", "Electronics repair counter", ["Cracked screen", "Touch not responding", "Battery swelling"]),
    ("Tax prep consultation", "Accounting office", ["Filing deadline approaching", "New side income", "Letter from the agency"]),
    ("Physical therapy intake", "Physical therapy clinic", ["Sore knee after running", "Back pain at work", "Post-surgery referral"]),
    ("Appliance repair visit", "Appliance service company", ["Fridge not cooling", "Washer leaking", "Oven not heating"]),
    ("Tire rotation", "Tire shop", ["Uneven wear", "Long drive planned", "Seasonal tire swap"]),
    ("Plumbing visit", "Plumbing company", ["Slow kitchen drain", "Running toilet", "Low water pressure"]),
    ("Bank account review", "Credit union branch", ["Loan paperwork", "Joint account setup", "Fee dispute"]),
    ("Piano tuning", "Piano technician", ["Recital coming up", "Sticky keys", "Moved the piano"]),
    ("Child dental visit", "Pediatric dentist", ["Loose tooth", "School form", "First visit"]),
    ("Skin check", "Dermatology office", ["Changing mole", "Rash that will not clear", "Annual screening"]),
    ("Bike tune-up", "Bike repair shop", ["Gears slipping", "Commute season", "Flat tire keeps returning"]),
    ("Driving test slot", "Licensing office", ["Learner permit expiring", "New job needs a license", "Failed first attempt"]),
]
AP_FLEX = ["Any weekday morning", "Lunch breaks only", "Evenings after six", "Weekends only",
           "Can drop off overnight", "Telehealth is fine for part of it", "Any time with a day's notice",
           "Only on days off", "Mornings before school", "Flexible but needs a ride",
           "Can switch to another location", "Any slot with a short wait"]
AP_TRIGGERS = ["Worry the problem gets worse", "Frustration with long waits", "Fear of a safety issue",
               "Stress about a fixed deadline", "Embarrassment about putting it off",
               "Pressure from family", "Previous appointment was cancelled", "Feeling brushed off by the front desk",
               "Anxiety about cost going up", "Wants it over with"]
AP_RISKS = ["Small fix turns into a big repair", "Deadline is missed", "Problem spreads",
            "Extra cost from waiting", "Time off work wasted", "Paperwork expires",
            "Pain or discomfort continues", "Trip has to be postponed", "Secondary damage at home"]
AP_LEVERS = ["Join the cancellation list", "Accept a different location", "Take any available provider",
             "Shorter visit now, full visit later", "Drop off and pick up later", "Early-morning slot",
             "Split the visit into two parts", "Bring all paperwork pre-filled", "Accept a trainee under supervision",
             "Agree to a standby call"]
AP_DILEMMAS = ["Earlier slot vs. preferred provider", "Sooner date vs. closer location",
               "Short visit now vs. full visit later", "Sooner slot vs. taking time off",
               "Any provider vs. the usual one", "Standby uncertainty vs. a fixed later date",
               "Pay a rush fee vs. wait", "Telehealth now vs. in person later"]


def gen_appointment(rng, kind):
    service, provider, reasons = rng.choice(AP_SERVICES)
    target = rng.randint(1, 30)
    offer = min(120, target + rng.randint(3, 45))
    if kind == "win":
        agreed = max(0, target - rng.randint(1, max(1, min(7, target))))
    elif kind == "short":
        agreed = rng.randint(target, offer)            # at target = no gain
    else:
        agreed = None
    row = [service, provider, rng.choice(reasons), target, offer, rng.choice(AP_FLEX),
           rng.choice(AP_TRIGGERS), rng.choice(AP_RISKS), rng.choice(AP_LEVERS), rng.choice(AP_DILEMMAS)]
    return row, agreed


# ---------------- tax payment plan (lower_is_better, USD/month) ----------------
TX_FILERS = ["Gig driver (self-employed)", "Freelance designer", "Retail employee with a side business",
             "Rideshare and delivery worker", "Online seller", "Home daycare provider", "Hairstylist renting a chair",
             "Contract nurse", "Musician with gig income", "Handyman (sole proprietor)",
             "Part-time tutor", "Food truck co-owner", "Seasonal landscaper", "Craft fair vendor",
             "Remote contractor", "Newly retired consultant"]
TX_REASONS = ["No estimated payments made", "Underestimated quarterly taxes", "Withholding set too low",
              "Two 1099 incomes, no withholding", "Sales grew faster than expected",
              "Cashed out a retirement account", "Lost a dependent credit", "Side income started mid-year",
              "Unemployment benefits were not taxed at the source", "Bonus pushed income higher",
              "Medical bills used the savings", "Moved states mid-year"]
TX_FILING = ["Return filed on time", "Return filed two weeks late", "Extension filed", "Amended return pending",
             "Return filed with a preparer", "Return filed, payment missed", "First year filing as self-employed"]
TX_TRIGGERS = ["Fear of penalties growing", "Embarrassed about the late filing", "Worried about rent",
               "Overwhelmed by the paperwork", "Wants it settled quickly", "Angry about the interest charges",
               "Anxious about a letter in the mail", "Confused by the notice", "Ashamed to ask for help",
               "Relieved a plan is possible"]
TX_RISKS = ["Default if the payment is too high", "Late-payment penalty keeps adding up",
            "Plan cancelled after a missed payment", "Refund next year applied to the debt",
            "Cash flow gap in the slow season", "Interest makes the plan longer", "Wage garnishment if ignored",
            "Lien on the account if ignored"]
TX_LEVERS = ["Autopay from checking", "Pay part up front", "Adjust withholding going forward",
             "Hardship documentation", "Higher payments in busy months", "Start estimated payments now",
             "Shorter plan with a bigger first payment", "Show a monthly budget", "Ask for penalty relief separately",
             "Payroll deduction"]
TX_DILEMMAS = ["Lower payment vs. longer plan", "Up-front payment vs. lower monthly",
               "Smaller payment vs. faster payoff", "Documented hardship vs. standard plan",
               "Seasonal schedule vs. fixed amount", "Autopay discount vs. flexibility",
               "Pay it off with savings vs. keep an emergency fund"]


def gen_tax(rng, kind):
    balance = rng.randrange(600, 25001, 50)
    target = max(30, int(round(balance / rng.uniform(18, 72) / 5.0)) * 5)
    proposed = min(3000, balance, target + max(10, int(round(target * rng.uniform(0.3, 2.0) / 5.0)) * 5))
    if proposed <= target:
        proposed = target + 10
    target, proposed = min(target, 3000), min(proposed, 3000)
    if kind == "win":
        agreed = max(25, target - max(5, int(round(target * rng.uniform(0.03, 0.2) / 5.0)) * 5))
    elif kind == "short":
        agreed = rng.randrange(target, proposed + 1, 5) if proposed - target >= 5 else proposed
    else:
        agreed = None
    row = [rng.choice(TX_FILERS), balance, rng.choice(TX_REASONS), target, proposed, rng.choice(TX_FILING),
           rng.choice(TX_TRIGGERS), rng.choice(TX_RISKS), rng.choice(TX_LEVERS), rng.choice(TX_DILEMMAS)]
    return row, agreed


DOMAINS = {
    "freelance_rate": dict(
        file="freelance_rate_scenarios.csv", gen=gen_freelance, direction="higher_is_better",
        head=["Service", "Client_Type", "Project_Hours", "Freelancer_Target_Rate_USD_per_hour",
              "Client_Opening_Offer_USD_per_hour", "Client_Budget_Note"], t=3),
    "appointment_booking": dict(
        file="appointment_booking_scenarios.csv", gen=gen_appointment, direction="lower_is_better",
        head=["Service", "Provider_Type", "Reason_For_Visit", "Requester_Target_Days_Until_Appointment",
              "Scheduler_First_Offer_Days", "Flexibility"], t=3),
    "tax_payment_plan": dict(
        file="tax_payment_plan_scenarios.csv", gen=gen_tax, direction="lower_is_better",
        head=["Filer_Type", "Balance_Owed_USD", "Reason_Balance_Owed", "Taxpayer_Target_Monthly_Payment_USD",
              "Agency_Proposed_Monthly_Payment_USD", "Filing_Status_Note"], t=3),
}


def generate(name, n, seed):
    spec = DOMAINS[name]
    rng = random.Random(f"{seed}:{name}")
    n_win, n_short = round(n * 0.4), round(n * 0.3)
    kinds = ["win"] * n_win + ["short"] * n_short + ["walk"] * (n - n_win - n_short)
    rng.shuffle(kinds)
    manip = set(rng.sample(range(n), max(1, n // 10)))
    header = ["Case_ID"] + spec["head"] + TAIL
    emb, vecs, rows = HashingEmbedder(), [], []
    for i, kind in enumerate(kinds):
        for _ in range(200):
            body, agreed = spec["gen"](rng, kind)
            target = float(body[spec["t"]])
            if kind == "win" and not compute_utility(target, agreed, spec["direction"]) > 0:
                continue
            if kind == "short" and compute_utility(target, agreed, spec["direction"]) > 0:
                continue
            v = emb(" ".join(str(x) for x in body))
            if all(cosine(v, u) <= DEDUP for u in vecs):
                break
        else:
            raise RuntimeError(f"{name}: could not draw a distinct row {i + 1}")
        vecs.append(v)
        rows.append([i + 1] + body + ["walk_away" if kind == "walk" else "agreement",
                                      "" if agreed is None else agreed,
                                      "yes" if i in manip else "no", ORIGIN])
    return header, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "emomas", "data"))
    ap.add_argument("--rows", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args(argv)
    for name, spec in DOMAINS.items():
        header, rows = generate(name, a.rows, a.seed)
        path = os.path.join(a.out, spec["file"])
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)
        print(f"{name}: wrote {len(rows)} rows -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
