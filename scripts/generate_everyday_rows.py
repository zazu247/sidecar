"""
Seeded template generator for the three everyday negotiation domains
(freelance_rate, appointment_booking, tax_payment_plan).

  python scripts/generate_everyday_rows.py [--out emomas/data] [--rows 100] [--seed 20261205]

SYNTHETIC DATA. No language model is used. Each row combines fictional
descriptors from the pools below with sampled numbers. Every row carries
Data_Origin = synthetic_template_v2, and the seeder keeps that label in
domain_payload. Rows are not real negotiations. Their recorded outcomes are claims that
scripts/replay_recorded_outcomes.py sends through the verifier. Nothing is
inserted as a win directly.

Outcome mix per file (exact, then shuffled): 40 % win (agreement strictly
better than target), 30 % short (agreement at or worse than target), 30 %
walk-away. About 10 % of rows are flagged as manipulated.
Generic descriptors only: no personal names and no real businesses or agencies.
Same seed gives the same files byte for byte.

v2 rules (every row is checked by check_row; a bad row raises, nothing is written):
  - each side has a number: the principal's opening ask and the other side's
    opening offer. The target lies strictly between them, and the agreed value
    lies between the two openings. A win sits between the target and the
    principal's own ask (never past it); a short agreement sits between the
    target and the other side's offer.
  - levers, dilemmas, flexibility, risks and reasons come from the service's
    (or filer's) own set: piano tuning never offers telehealth, a dog walker
    never reuses a template, a self-employed filer never gets payroll deduction.
  - project hours and appointment waits are capped per service.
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

ORIGIN = "synthetic_template_v2"
TAIL = ["Emotional_Trigger", "Objective_Risk", "Compromise_Lever", "Decision_Dilemma",
        "Outcome", "Agreed_Value", "Manipulation_Flag", "Data_Origin"]
DEDUP = 0.88


class BadRow(ValueError):
    pass


def need(cond, msg):
    if not cond:
        raise BadRow(msg)


# ---------------- freelance rate (higher_is_better, USD/h) ----------------
# kind -> levers, dilemmas, risks that fit every service of that kind
FL_KINDS = {
    "digital": dict(
        levers=["Fewer revision rounds at the lower rate", "Deposit up front, rest on delivery",
                "Flat fee with a scope cap", "Rush fee for the deadline",
                "Discount in exchange for a testimonial", "Split into two paid phases",
                "Client sends all source files in one batch", "Prepaid package of hours"],
        dilemmas=["Rate vs. landing a repeat client", "Faster start vs. full rate",
                  "Lower rate now vs. walking away", "Flat fee vs. hourly",
                  "Portfolio piece vs. fair pay", "Deposit vs. trust", "Referral potential vs. margin"],
        risks=["Undercharging sets a low anchor for repeat work", "Scope creep if the files are messy",
               "Unpaid revision rounds", "Late payment after delivery", "Hours run over the estimate",
               "Client cancels mid-project", "Burnout from a cheap rush job"]),
    "admin": dict(
        levers=["Deposit up front, rest on delivery", "Prepaid package of hours", "Flat fee with a scope cap",
                "Monthly retainer", "Rate review after the first month", "Weekday-only schedule",
                "Client sorts the source records first", "Rush fee for the deadline"],
        dilemmas=["Steady retainer vs. higher one-off rate", "Discount vs. guaranteed hours",
                  "Flat fee vs. hourly", "Rate vs. landing a repeat client", "Lower rate now vs. walking away"],
        risks=["Records are messier than described", "Hours run over the estimate",
               "Late payment after delivery", "Undercharging sets a low anchor for repeat work",
               "Client cancels mid-project", "Weekend work eats into other clients"]),
    "hands_on": dict(
        levers=["Deposit up front, rest on delivery", "Weekday-only schedule", "Flat fee for the whole job",
                "Client clears the space before arrival", "Travel fee waived for a bundled second job",
                "Weekend premium instead of a lower base rate"],
        dilemmas=["Weekend work vs. a premium", "Flat fee vs. hourly", "Rate vs. landing a repeat client",
                  "Lower rate now vs. walking away", "Referral potential vs. margin"],
        risks=["Hours run over the estimate", "Client cancels the day before", "Equipment wear not covered",
               "Late payment after the job", "Travel time goes unpaid", "Physical strain from a rushed job"]),
    "teaching": dict(
        levers=["Prepaid package of lessons", "Weekly standing time slot", "Online sessions at a lower rate",
                "24-hour cancellation policy", "Rate review after the first month",
                "Lessons at the teacher's place to save travel"],
        dilemmas=["Package discount vs. per-lesson rate", "Steady weekly student vs. higher rate",
                  "Online vs. in-person rate", "Rate vs. landing a repeat client", "Referral potential vs. margin"],
        risks=["Last-minute cancellations", "Student stops after a few sessions", "Travel time goes unpaid",
               "Undercharging sets a low anchor for repeat work", "Late payment for the month"]),
}
# (service, kind, typical target-rate range USD/h, (min, max) project hours, extra levers)
FL_SERVICES = [
    ("Logo design", "digital", (40, 90), (4, 25), ["Reuse of an existing template"]),
    ("Bookkeeping catch-up", "admin", (35, 70), (5, 40), []),
    ("Website copywriting", "digital", (45, 100), (4, 30), []),
    ("Algebra tutoring", "teaching", (25, 60), (4, 30), ["Small group session with a classmate"]),
    ("Furniture assembly", "hands_on", (25, 50), (1, 8), []),
    ("Wedding photography editing", "digital", (40, 85), (6, 30), []),
    ("Spreadsheet cleanup", "admin", (30, 65), (2, 15), ["Reuse of an existing template"]),
    ("Social media scheduling", "digital", (25, 55), (4, 30), ["Monthly retainer"]),
    ("Résumé editing", "digital", (30, 70), (1, 5), ["Reuse of an existing template"]),
    ("Dog walking route", "hands_on", (18, 30), (5, 30), ["Recurring weekday booking"]),
    ("Garden cleanup", "hands_on", (22, 45), (2, 16), ["Client provides yard waste bags and disposal"]),
    ("Podcast audio editing", "digital", (35, 80), (3, 30), ["Monthly retainer"]),
    ("Translation, Spanish to English", "digital", (35, 75), (3, 40), []),
    ("Small app bug fixing", "digital", (60, 140), (2, 30), []),
    ("Event setup crew", "hands_on", (20, 40), (3, 12), []),
    ("Product photography", "digital", (45, 110), (2, 16), ["Client supplies the props"]),
    ("Piano lessons", "teaching", (30, 70), (4, 20), []),
    ("Grant proposal proofreading", "digital", (40, 90), (2, 12), []),
    ("Moving help, two people", "hands_on", (25, 55), (2, 10), ["Client packs all boxes beforehand"]),
    ("House painting, one room", "hands_on", (30, 60), (4, 14), ["Client buys the paint and supplies"]),
    ("Data entry backlog", "admin", (18, 35), (5, 40), []),
    ("Video captioning", "digital", (25, 50), (2, 20), []),
    ("Menu redesign", "digital", (40, 85), (3, 15), ["Reuse of an existing template"]),
    ("Closet organizing", "hands_on", (30, 60), (2, 8), ["Client buys the bins and shelving"]),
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
             "Prefers paying per milestone", "Can pay more if the job is done quickly",
             "Expects ongoing monthly work", "Comparing three quotes", "Cash flow tight until month end",
             "Boss must approve anything above the opening offer"]
FL_TRIGGERS = ["Client says the work looks simple", "Client is anxious about a deadline",
               "Client was burned by a previous freelancer", "Client praises the portfolio then lowballs",
               "Client sounds rushed and impatient", "Client mentions a tight family budget",
               "Client is excited but vague about scope", "Client hints at lots of future work",
               "Client is skeptical of hourly billing", "Client apologizes for the low offer",
               "Client compares the rate to their own wage", "Client wants an answer today"]
FL_BY_NAME = {s[0]: s for s in FL_SERVICES}


def fl_allowed(service):
    _, kind, _, _, extra = FL_BY_NAME[service]
    k = FL_KINDS[kind]
    return dict(levers=k["levers"] + extra, dilemmas=k["dilemmas"], risks=k["risks"])


def gen_freelance(rng, kind):
    service, _, (lo, hi), (h_lo, h_hi), _ = rng.choice(FL_SERVICES)
    ok = fl_allowed(service)
    target = rng.randint(lo, hi)
    ask = min(200, target + max(2, int(round(target * rng.uniform(0.08, 0.30)))))
    offer = max(15, int(round(target * rng.uniform(0.55, 0.88))))
    offer = min(offer, target - 2)
    if kind == "win":
        agreed = rng.randint(target + 1, ask)          # better than target, never past own ask
    elif kind == "short":
        agreed = rng.randint(offer, target)            # at target = no gain
    else:
        agreed = None
    row = [service, rng.choice(FL_CLIENTS), rng.randint(h_lo, h_hi), target, ask, offer,
           rng.choice(FL_BUDGET), rng.choice(FL_TRIGGERS), rng.choice(ok["risks"]),
           rng.choice(ok["levers"]), rng.choice(ok["dilemmas"])]
    return row, agreed


def check_freelance(r):
    s = FL_BY_NAME.get(r["Service"])
    need(s is not None, f"unknown service {r['Service']!r}")
    ok = fl_allowed(r["Service"])
    h_lo, h_hi = s[3]
    need(h_lo <= int(r["Project_Hours"]) <= h_hi,
         f"{r['Service']}: {r['Project_Hours']} h outside {h_lo}-{h_hi}")
    need(r["Compromise_Lever"] in ok["levers"], f"{r['Service']}: lever {r['Compromise_Lever']!r} does not fit")
    need(r["Decision_Dilemma"] in ok["dilemmas"], f"{r['Service']}: dilemma {r['Decision_Dilemma']!r} does not fit")
    need(r["Objective_Risk"] in ok["risks"], f"{r['Service']}: risk {r['Objective_Risk']!r} does not fit")


# ---------------- appointment booking (lower_is_better, days) ----------------
# kind -> flexibility, levers, dilemmas, risks valid for every service of that kind
AP_KINDS = {
    "clinic": dict(
        flex=["Any weekday morning", "Lunch breaks only", "Evenings after six", "Only on days off",
              "Can switch to another location", "Any slot with a short wait", "Any time with a day's notice"],
        levers=["Join the cancellation list", "Accept a different location", "Take any available provider",
                "Shorter visit now, full visit later", "Early-morning slot", "Bring all paperwork pre-filled",
                "Agree to a standby call"],
        dilemmas=["Earlier slot vs. preferred provider", "Sooner date vs. closer location",
                  "Short visit now vs. full visit later", "Sooner slot vs. taking time off",
                  "Any provider vs. the usual one", "Standby uncertainty vs. a fixed later date"],
        risks=["Problem gets worse while waiting", "Pain or discomfort continues", "Time off work wasted",
               "Extra cost from waiting"]),
    "vet": dict(
        flex=["Any weekday morning", "Evenings after six", "Weekends only", "Can drop the pet off for the day",
              "Can switch to another location", "Any time with a day's notice"],
        levers=["Join the cancellation list", "Accept a different location", "See any available vet",
                "Drop the pet off for the day", "Early-morning slot", "Agree to a standby call"],
        dilemmas=["Earlier slot vs. the usual vet", "Sooner date vs. closer location",
                  "Drop-off day vs. a later fixed slot", "Standby uncertainty vs. a fixed later date"],
        risks=["Pet's condition gets worse", "Vaccines lapse before boarding", "Extra cost from waiting",
               "Time off work wasted"]),
    "vehicle": dict(
        flex=["Any weekday morning", "Weekends only", "Can drop off overnight", "Only on days off",
              "Flexible but needs a ride", "Can switch to another location"],
        levers=["Drop off and pick up later", "Accept a different location", "Early-morning slot",
                "Agree to a standby call", "Join the cancellation list"],
        dilemmas=["Drop off for the day vs. wait for a later slot", "Sooner date vs. closer location",
                  "Standby uncertainty vs. a fixed later date", "Sooner slot vs. taking time off",
                  "Pay a rush fee vs. wait"],
        risks=["Small fix turns into a big repair", "Safety risk while driving", "Trip has to be postponed",
               "Extra cost from waiting"]),
    "home": dict(
        flex=["Any weekday morning", "Evenings after six", "Weekends only", "Any time with a day's notice",
              "A neighbor can let the technician in", "Only on days off"],
        levers=["Join the cancellation list", "Accept a wide arrival window", "Take any available technician",
                "Agree to a standby call", "Early-morning slot", "Pay an after-hours fee"],
        dilemmas=["Wide arrival window vs. a fixed later time", "Any technician vs. the usual one",
                  "Pay a rush fee vs. wait", "Standby uncertainty vs. a fixed later date",
                  "Sooner slot vs. taking time off"],
        risks=["Small fix turns into a big repair", "Extra cost from waiting", "Time off work wasted"]),
    "counter": dict(
        flex=["Lunch breaks only", "Evenings after six", "Weekends only", "Can switch to another location",
              "Any slot with a short wait"],
        levers=["Accept a different location", "Early-morning slot", "Walk in and wait on standby",
                "Join the cancellation list"],
        dilemmas=["Sooner date vs. closer location", "Standby uncertainty vs. a fixed later date",
                  "Sooner slot vs. taking time off"],
        risks=["Deadline is missed", "Extra cost from waiting", "Time off work wasted"]),
    "office": dict(
        flex=["Any weekday morning", "Lunch breaks only", "Only on days off",
              "Can switch to another location", "Any time with a day's notice"],
        levers=["Accept a different location", "Early-morning slot", "Bring all paperwork pre-filled",
                "Join the cancellation list", "Agree to a standby call"],
        dilemmas=["Sooner date vs. closer location", "Sooner slot vs. taking time off",
                  "Standby uncertainty vs. a fixed later date"],
        risks=["Deadline is missed", "Paperwork expires", "Extra cost from waiting", "Time off work wasted"]),
}
REMOTE = dict(flex=["Video call is fine for part of it"],
              levers=["Start with a video call"],
              dilemmas=["Video call now vs. in person later"])
# (service, provider, kind, reasons, max days of wait, remote ok, extras {flex/levers/dilemmas/risks})
AP_SERVICES = [
    ("Dental cleaning", "Dental clinic", "clinic", ["Tooth sensitivity", "Overdue checkup", "Chipped filling"],
     60, False, dict(levers=["Accept a hygiene student under supervision"])),
    ("Brake inspection", "Auto repair shop", "vehicle", ["Grinding noise when braking", "Warning light on",
                                                         "Road trip coming up"], 14, False, {}),
    ("Haircut", "Barbershop", "counter", ["Job interview coming up", "Family photo day",
                                         "Grown out after a busy month"], 14, False,
     dict(levers=["See any available barber"], dilemmas=["Any barber vs. the usual one"],
          risks=["Looks unkempt for the event"])),
    ("Annual physical", "Primary care office", "clinic", ["Work form needs a signature", "Insurance renewal",
                                                          "Routine checkup"], 90, True,
     dict(risks=["Paperwork expires"])),
    ("Eye exam", "Optometry office", "clinic", ["Blurry vision at night", "Broken glasses",
                                                "New prescription needed"], 45, False, {}),
    ("Vet checkup", "Veterinary clinic", "vet", ["Dog limping", "Cat not eating well", "Vaccines due"], 21, False, {}),
    ("Furnace tune-up", "Heating contractor", "home", ["Cold snap forecast", "Strange smell from the vents",
                                                       "Landlord requires it"], 30, False,
     dict(risks=["No heat during a cold snap"])),
    ("Passport renewal photo", "Print and ship store", "counter", ["Trip in a few weeks", "Expired passport",
                                                                   "Visa paperwork"], 7, False,
     dict(risks=["Trip has to be postponed"])),
    ("Phone screen repair", "Electronics repair counter", "counter", ["Cracked screen", "Touch not responding",
                                                                      "Battery swelling"], 10, False,
     dict(levers=["Drop off the phone and pick it up later"], risks=["Crack spreads across the screen"])),
    ("Tax prep consultation", "Accounting office", "office", ["Filing deadline approaching", "New side income",
                                                              "Letter from the agency"], 45, True, {}),
    ("Physical therapy intake", "Physical therapy clinic", "clinic", ["Sore knee after running",
                                                                     "Back pain at work", "Post-surgery referral"],
     45, True, dict(levers=["Accept a supervised therapy student"])),
    ("Appliance repair visit", "Appliance service company", "home", ["Fridge not cooling", "Washer leaking",
                                                                     "Oven not heating"], 21, False,
     dict(risks=["Secondary damage at home", "Food spoils while waiting"])),
    ("Tire rotation", "Tire shop", "vehicle", ["Uneven wear", "Long drive planned", "Seasonal tire swap"], 21, False, {}),
    ("Plumbing visit", "Plumbing company", "home", ["Slow kitchen drain", "Running toilet", "Low water pressure"],
     21, False, dict(risks=["Secondary damage at home", "Water bill keeps climbing"])),
    ("Bank account review", "Credit union branch", "office", ["Loan paperwork", "Joint account setup",
                                                              "Fee dispute"], 30, True, {}),
    ("Piano tuning", "Piano technician", "home", ["Recital coming up", "Sticky keys", "Moved the piano"], 45, False,
     dict(risks=["Recital sounds off", "Practice suffers on an out-of-tune piano"])),
    ("Child dental visit", "Pediatric dentist", "clinic", ["Loose tooth", "School form", "First visit"], 60, False,
     dict(risks=["School form deadline passes"])),
    ("Skin check", "Dermatology office", "clinic", ["Changing mole", "Rash that will not clear",
                                                    "Annual screening"], 120, True, {}),
    ("Bike tune-up", "Bike repair shop", "vehicle", ["Gears slipping", "Commute season",
                                                     "Flat tire keeps returning"], 21, False,
     dict(risks=["Commute by bike is unsafe"])),
    ("Driving test slot", "Licensing office", "office", ["Learner permit expiring", "New job needs a license",
                                                         "Failed first attempt"], 90, False, {}),
]
AP_TRIGGERS = ["Worry the problem gets worse", "Frustration with long waits", "Fear of a safety issue",
               "Stress about a fixed deadline", "Embarrassment about putting it off",
               "Pressure from family", "Previous appointment was cancelled", "Feeling brushed off by the front desk",
               "Anxiety about cost going up", "Wants it over with"]
AP_BY_NAME = {s[0]: s for s in AP_SERVICES}


def ap_allowed(service):
    _, _, kind, reasons, maxd, remote, extra = AP_BY_NAME[service]
    k = AP_KINDS[kind]
    out = {f: list(k[f]) + list(extra.get(f, [])) for f in ("flex", "levers", "dilemmas", "risks")}
    if remote:
        for f in ("flex", "levers", "dilemmas"):
            out[f] += REMOTE[f]
    out["reasons"], out["max_days"] = reasons, maxd
    return out


def gen_appointment(rng, kind):
    service, provider, _, _, maxd, _, _ = rng.choice(AP_SERVICES)
    ok = ap_allowed(service)
    target = rng.randint(1, max(2, maxd // 3))
    ask = rng.randint(max(0, target - max(1, target // 2) - 1), target - 1)   # own opening, earlier
    offer = rng.randint(target + 2, maxd)
    if kind == "win":
        agreed = rng.randint(ask, target - 1)          # earlier than target, never before own ask
    elif kind == "short":
        agreed = rng.randint(target, offer)            # at target = no gain
    else:
        agreed = None
    row = [service, provider, rng.choice(ok["reasons"]), target, ask, offer, rng.choice(ok["flex"]),
           rng.choice(AP_TRIGGERS), rng.choice(ok["risks"]), rng.choice(ok["levers"]), rng.choice(ok["dilemmas"])]
    return row, agreed


def check_appointment(r):
    s = AP_BY_NAME.get(r["Service"])
    need(s is not None, f"unknown service {r['Service']!r}")
    need(r["Provider_Type"] == s[1], f"{r['Service']}: provider {r['Provider_Type']!r}")
    ok = ap_allowed(r["Service"])
    need(float(r["Scheduler_First_Offer_Days"]) <= ok["max_days"],
         f"{r['Service']}: wait {r['Scheduler_First_Offer_Days']} days over {ok['max_days']}")
    for col, f in (("Reason_For_Visit", "reasons"), ("Flexibility", "flex"), ("Objective_Risk", "risks"),
                   ("Compromise_Lever", "levers"), ("Decision_Dilemma", "dilemmas")):
        need(r[col] in ok[f], f"{r['Service']}: {col} {r[col]!r} does not fit")
    if not s[5]:
        text = " ".join(r[c] for c in ("Flexibility", "Compromise_Lever", "Decision_Dilemma")).lower()
        need("video" not in text and "telehealth" not in text, f"{r['Service']}: remote option offered")


# ---------------- tax payment plan (lower_is_better, USD/month) ----------------
# (filer, has employer payroll, has withholding (wages or pension), self-employed)
TX_FILERS = [("Gig driver (self-employed)", False, False, True), ("Freelance designer", False, False, True),
             ("Retail employee with a side business", True, True, True),
             ("Rideshare and delivery worker", False, False, True), ("Online seller", False, False, True),
             ("Home daycare provider", False, False, True), ("Hairstylist renting a chair", False, False, True),
             ("Contract nurse (1099)", False, False, True), ("Musician with gig income", False, False, True),
             ("Handyman (sole proprietor)", False, False, True), ("Part-time tutor", False, False, True),
             ("Food truck co-owner", False, False, True), ("Seasonal landscaper", False, False, True),
             ("Craft fair vendor", False, False, True), ("Remote contractor", False, False, True),
             ("Newly retired consultant", False, True, True), ("Office worker with a year-end bonus", True, True, False),
             ("Warehouse employee with a second job", True, True, False)]
# item -> requirement: None (anyone), "payroll", "withholding", "se", "seasonal"
TX_REASONS = {"No estimated payments made": "se", "Underestimated quarterly taxes": "se",
              "Withholding set too low": "withholding", "Two 1099 incomes, no withholding": "se",
              "Business income grew faster than expected": "se", "Cashed out a retirement account": None,
              "Lost a dependent credit": None, "Side income started mid-year": "se",
              "Unemployment benefits were not taxed at the source": None,
              "Bonus pushed income higher": "payroll", "Medical bills used the savings": None,
              "Moved states mid-year": None}
TX_FILING = {"Return filed on time": None, "Return filed two weeks late": None, "Extension filed": None,
             "Amended return pending": None, "Return filed with a preparer": None,
             "Return filed, payment missed": None, "First year filing as self-employed": "se"}
TX_TRIGGERS = ["Fear of penalties growing", "Embarrassed about the late filing", "Worried about rent",
               "Overwhelmed by the paperwork", "Wants it settled quickly", "Angry about the interest charges",
               "Anxious about a letter in the mail", "Confused by the notice", "Ashamed to ask for help",
               "Relieved a plan is possible"]
TX_RISKS = {"Default if the payment is too high": None, "Late-payment penalty keeps adding up": None,
            "Plan cancelled after a missed payment": None, "Refund next year applied to the balance": None,
            "Cash flow gap in the slow season": "seasonal", "Interest makes the plan longer": None,
            "Wage garnishment if ignored": "payroll", "Levy on business receivables if ignored": "se"}
TX_LEVERS = {"Autopay from checking": None, "Pay part up front": None,
             "Adjust withholding going forward": "withholding", "Hardship documentation": None,
             "Higher payments in busy months": "seasonal", "Start estimated payments now": "se",
             "Shorter plan with a bigger first payment": None, "Show a monthly budget": None,
             "Ask for penalty relief separately": None, "Payroll deduction": "payroll"}
TX_DILEMMAS = {"Lower payment vs. longer plan": None, "Up-front payment vs. lower monthly": None,
               "Smaller payment vs. faster payoff": None, "Documented hardship vs. standard plan": None,
               "Seasonal schedule vs. fixed amount": "seasonal", "Autopay vs. flexibility": None,
               "Pay it off with savings vs. keep an emergency fund": None}
TX_BY_NAME = {f[0]: f for f in TX_FILERS}


def tx_fits(filer, pool):
    _, payroll, withholding, se = TX_BY_NAME[filer]
    # seasonal: business income that swings by season (not a retiree or a wage earner)
    has = {None: True, "payroll": payroll, "withholding": withholding, "se": se,
           "seasonal": se and not withholding}
    return [k for k, req in pool.items() if has[req]]


def _r5(x):
    return int(round(x / 5.0)) * 5


def gen_tax(rng, kind):
    filer = rng.choice(TX_FILERS)[0]
    balance = rng.randrange(600, 25001, 50)
    target = min(2500, max(40, _r5(balance / rng.uniform(18, 72))))
    ask = max(25, target - max(5, _r5(target * rng.uniform(0.10, 0.35))))
    proposed = min(3000, balance, target + max(10, _r5(target * rng.uniform(0.3, 2.0))))
    if kind == "win":
        agreed = rng.randrange(ask, target, 5) if target - ask >= 5 else ask   # below target, not below own offer
    elif kind == "short":
        agreed = rng.randrange(target, proposed + 1, 5) if proposed - target >= 5 else proposed
    else:
        agreed = None
    row = [filer, balance, rng.choice(tx_fits(filer, TX_REASONS)), target, ask, proposed,
           rng.choice(tx_fits(filer, TX_FILING)), rng.choice(TX_TRIGGERS), rng.choice(tx_fits(filer, TX_RISKS)),
           rng.choice(tx_fits(filer, TX_LEVERS)), rng.choice(tx_fits(filer, TX_DILEMMAS))]
    return row, agreed


def check_tax(r):
    f = r["Filer_Type"]
    need(f in TX_BY_NAME, f"unknown filer {f!r}")
    for col, pool in (("Reason_Balance_Owed", TX_REASONS), ("Filing_Status_Note", TX_FILING),
                      ("Objective_Risk", TX_RISKS), ("Compromise_Lever", TX_LEVERS),
                      ("Decision_Dilemma", TX_DILEMMAS)):
        need(r[col] in tx_fits(f, pool), f"{f}: {col} {r[col]!r} does not fit")
    bal = float(r["Balance_Owed_USD"])
    need(float(r["Agency_Proposed_Monthly_Payment_USD"]) <= bal, f"{f}: monthly payment above the balance")


DOMAINS = {
    "freelance_rate": dict(
        file="freelance_rate_scenarios.csv", gen=gen_freelance, check=check_freelance,
        direction="higher_is_better",
        head=["Service", "Client_Type", "Project_Hours", "Freelancer_Target_Rate_USD_per_hour",
              "Freelancer_Opening_Ask_USD_per_hour", "Client_Opening_Offer_USD_per_hour", "Client_Budget_Note"],
        target="Freelancer_Target_Rate_USD_per_hour", ask="Freelancer_Opening_Ask_USD_per_hour",
        other="Client_Opening_Offer_USD_per_hour", lo=15, hi=200),
    "appointment_booking": dict(
        file="appointment_booking_scenarios.csv", gen=gen_appointment, check=check_appointment,
        direction="lower_is_better",
        head=["Service", "Provider_Type", "Reason_For_Visit", "Requester_Target_Days_Until_Appointment",
              "Requester_Opening_Ask_Days", "Scheduler_First_Offer_Days", "Flexibility"],
        target="Requester_Target_Days_Until_Appointment", ask="Requester_Opening_Ask_Days",
        other="Scheduler_First_Offer_Days", lo=0, hi=120),
    "tax_payment_plan": dict(
        file="tax_payment_plan_scenarios.csv", gen=gen_tax, check=check_tax, direction="lower_is_better",
        head=["Filer_Type", "Balance_Owed_USD", "Reason_Balance_Owed", "Taxpayer_Target_Monthly_Payment_USD",
              "Taxpayer_Opening_Offer_Monthly_Payment_USD", "Agency_Proposed_Monthly_Payment_USD",
              "Filing_Status_Note"],
        target="Taxpayer_Target_Monthly_Payment_USD", ask="Taxpayer_Opening_Offer_Monthly_Payment_USD",
        other="Agency_Proposed_Monthly_Payment_USD", lo=25, hi=3000),
}


def check_row(name, r):
    """Raise BadRow unless the row is consistent. r: {column: string value}."""
    spec = DOMAINS[name]
    t, a, o = (float(r[spec[k]]) for k in ("target", "ask", "other"))
    for label, v in (("target", t), ("ask", a), ("other side", o)):
        need(spec["lo"] <= v <= spec["hi"], f"{label} {v} outside {spec['lo']}-{spec['hi']}")
    need(min(a, o) < t < max(a, o), f"target {t} not strictly between own ask {a} and other side {o}")
    better_ask = a > t if spec["direction"] == "higher_is_better" else a < t
    need(better_ask, f"own ask {a} is not better than target {t}")
    oc, av = r["Outcome"], r["Agreed_Value"]
    need(oc in ("agreement", "walk_away"), f"Outcome {oc!r}")
    if oc == "agreement":
        ag = float(av)
        need(min(a, o) <= ag <= max(a, o), f"agreed {ag} outside [{min(a, o)}, {max(a, o)}] (own ask, other side)")
    else:
        need(av == "", "walk_away with an Agreed_Value")
    need(r["Manipulation_Flag"] in ("yes", "no"), f"Manipulation_Flag {r['Manipulation_Flag']!r}")
    need(r["Data_Origin"] == ORIGIN, "Data_Origin label")
    spec["check"](r)


def generate(name, n, seed):
    spec = DOMAINS[name]
    rng = random.Random(f"{seed}:{name}")
    n_win, n_short = round(n * 0.4), round(n * 0.3)
    kinds = ["win"] * n_win + ["short"] * n_short + ["walk"] * (n - n_win - n_short)
    rng.shuffle(kinds)
    manip = set(rng.sample(range(n), max(1, n // 10)))
    header = ["Case_ID"] + spec["head"] + TAIL
    ti = spec["head"].index(spec["target"])
    emb, vecs, rows = HashingEmbedder(), [], []
    for i, kind in enumerate(kinds):
        for _ in range(200):
            body, agreed = spec["gen"](rng, kind)
            target = float(body[ti])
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
        row = [i + 1] + body + ["walk_away" if kind == "walk" else "agreement",
                                "" if agreed is None else agreed, "yes" if i in manip else "no", ORIGIN]
        rec = {h: str(x) for h, x in zip(header, row)}
        try:
            check_row(name, rec)
        except BadRow as e:
            raise BadRow(f"{name} row {i + 1}: {e}") from None
        rows.append(row)
    return header, rows


def check_file(name, path):
    """Re-read a written file and check every row (also usable on its own)."""
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        want = ["Case_ID"] + DOMAINS[name]["head"] + TAIL
        need(rd.fieldnames == want, f"{path}: header {rd.fieldnames} != {want}")
        recs = list(rd)
    for i, r in enumerate(recs, start=1):
        try:
            check_row(name, r)
        except BadRow as e:
            raise BadRow(f"{path} row {i}: {e}") from None
    return len(recs)


def selftest():
    """Known-bad rows must fail loudly; generated rows must pass."""
    good = {}
    for name in DOMAINS:
        header, rows = generate(name, 20, 1)
        good[name] = [{h: str(x) for h, x in zip(header, r)} for r in rows]
    agreed = lambda name: next(dict(r) for r in good[name] if r["Outcome"] == "agreement")  # noqa: E731
    bad = []
    r = agreed("tax_payment_plan")                       # the $230-under-$260 case
    r.update(Taxpayer_Target_Monthly_Payment_USD="260", Taxpayer_Opening_Offer_Monthly_Payment_USD="240",
             Agency_Proposed_Monthly_Payment_USD="400", Agreed_Value="230")
    bad.append(("tax_payment_plan", r, "outside"))
    r = agreed("freelance_rate")
    r["Agreed_Value"] = str(float(r["Freelancer_Opening_Ask_USD_per_hour"]) + 1)
    bad.append(("freelance_rate", r, "outside"))
    r = dict(good["appointment_booking"][0])
    r.update(Service="Piano tuning", Provider_Type="Piano technician", Reason_For_Visit="Sticky keys",
             Flexibility="Any weekday morning", Objective_Risk="Recital sounds off",
             Compromise_Lever="Start with a video call", Decision_Dilemma="Any technician vs. the usual one",
             Scheduler_First_Offer_Days=str(min(45, float(r["Scheduler_First_Offer_Days"]))))
    bad.append(("appointment_booking", r, "does not fit"))
    r = dict(good["freelance_rate"][0])
    r.update(Service="Furniture assembly", Project_Hours="40", Compromise_Lever="Weekday-only schedule",
             Decision_Dilemma="Flat fee vs. hourly", Objective_Risk="Hours run over the estimate")
    bad.append(("freelance_rate", r, "h outside"))
    r = dict(good["freelance_rate"][0])
    r.update(Service="Dog walking route", Project_Hours="10", Compromise_Lever="Reuse of an existing template",
             Decision_Dilemma="Flat fee vs. hourly", Objective_Risk="Hours run over the estimate")
    bad.append(("freelance_rate", r, "does not fit"))
    r = dict(good["tax_payment_plan"][0])
    r.update(Filer_Type="Gig driver (self-employed)", Compromise_Lever="Payroll deduction",
             Reason_Balance_Owed="No estimated payments made", Objective_Risk="Interest makes the plan longer",
             Filing_Status_Note="Return filed on time", Decision_Dilemma="Lower payment vs. longer plan")
    bad.append(("tax_payment_plan", r, "does not fit"))
    for name, row, why in bad:
        try:
            check_row(name, row)
        except BadRow as e:
            assert why in str(e), (why, str(e))
        else:
            raise AssertionError(f"{name}: bad row passed ({why})")
    print(f"generator selftest OK: {sum(len(v) for v in good.values())} generated rows pass, "
          f"{len(bad)} known-bad rows rejected")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "emomas", "data"))
    ap.add_argument("--rows", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--check", action="store_true", help="only check the existing files in --out")
    ap.add_argument("--selftest", action="store_true", help="check that known-bad rows are rejected")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.check:
        for name, spec in DOMAINS.items():
            print(f"{name}: {check_file(name, os.path.join(a.out, spec['file']))} rows OK")
        return 0
    built = {name: generate(name, a.rows, a.seed) for name in DOMAINS}   # all checked before any write
    for name, (header, rows) in built.items():
        path = os.path.join(a.out, DOMAINS[name]["file"])
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)
        check_file(name, path)
        print(f"{name}: wrote {len(rows)} rows -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
