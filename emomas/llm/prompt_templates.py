"""
Dataset-specific prompt templates for different negotiation scenarios
"""

from typing import Dict, Any

# Everyday domains. context: (label, metadata key) lines shown to both sides.
EVERYDAY_PROMPTS = {
    "freelance_rate": dict(
        seller_role="a freelancer negotiating your hourly rate with a prospective client",
        buyer_role="a client negotiating the hourly rate of a freelancer you want to hire",
        seller_label="Freelancer", buyer_label="Client", unit="USD per hour",
        say='"$X per hour"',
        seller_goal="get the HIGHEST hourly rate you can while still landing the job",
        buyer_goal="pay as LITTLE per hour as is reasonable while still hiring this freelancer",
        context=[("Service", "service"), ("Client", "client_type"),
                 ("Estimated hours", "project_hours"), ("Client budget note", "client_budget_note")],
        extract=("hourly rate in US dollars", """
Examples:
- "I charge $45 per hour" → 45
- "How about 38 dollars an hour?" → 38
- "$60/hr is my rate" → 60"""),
        emotion_context="freelance rate negotiation message", trigger_side="buyer"),
    "appointment_booking": dict(
        seller_role="a person booking an appointment, negotiating with the scheduler for an earlier slot",
        buyer_role="a front-desk scheduler offering appointment slots",
        seller_label="Requester", buyer_label="Scheduler", unit="days from today",
        say='"in X days"',
        seller_goal="get the EARLIEST appointment you can (fewest days from today)",
        buyer_goal="fit the person into the schedule without disrupting other bookings; earlier slots are scarce",
        context=[("Service", "service"), ("Provider", "provider_type"),
                 ("Reason for the visit", "reason_for_visit"), ("Requester flexibility", "flexibility")],
        extract=("days until the appointment", """
Examples:
- "I can see you in 12 days" → 12
- "How about next week?" → 7
- "Two weeks from today" → 14
- "Tomorrow" → 1"""),
        emotion_context="appointment scheduling message", trigger_side="seller"),
    "tax_payment_plan": dict(
        seller_role="a taxpayer negotiating a monthly installment plan for a tax balance with the tax agency",
        buyer_role="a tax agency representative setting up an installment plan",
        seller_label="Taxpayer", buyer_label="Agency", unit="USD per month",
        say='"$X per month"',
        seller_goal="get the LOWEST monthly payment you can realistically keep up with",
        buyer_goal="collect the balance quickly with a monthly payment the taxpayer can keep up with",
        context=[("Filer", "filer_type"), ("Balance owed (USD)", "balance_owed"),
                 ("Why the balance is owed", "reason_balance_owed"),
                 ("Filing status", "filing_status_note")],
        extract=("monthly payment in US dollars", """
Examples:
- "I can pay $150 a month" → 150
- "The plan would be 320 dollars per month" → 320
- "$1,200 monthly" → 1200"""),
        emotion_context="tax payment plan negotiation message", trigger_side="seller"),
}


class PromptTemplates:
    """
    Manages dataset-specific prompts for different negotiation contexts
    """
    
    @staticmethod
    def get_creditor_prompt(scenario_type: str, config: Dict[str, Any], emotion_config: Dict[str, Any], 
                           timeline_text: str = "", debt_info: Dict[str, Any] = None) -> str:
        """
        Get creditor prompt based on scenario type
        """
        if scenario_type == "debt":
            return PromptTemplates._get_debt_creditor_prompt(config, emotion_config, timeline_text, debt_info)
        elif scenario_type == "disaster":
            return PromptTemplates._get_disaster_creditor_prompt(config, emotion_config, timeline_text, debt_info)
        elif scenario_type == "student":
            return PromptTemplates._get_student_creditor_prompt(config, emotion_config, timeline_text, debt_info)
        elif scenario_type == "medical":
            return PromptTemplates._get_medical_creditor_prompt(config, emotion_config, timeline_text, debt_info)
        elif scenario_type in EVERYDAY_PROMPTS:
            return PromptTemplates._get_everyday_seller_prompt(scenario_type, config, emotion_config,
                                                              timeline_text, debt_info or {})
        else:
            # Default to debt collection
            return PromptTemplates._get_debt_creditor_prompt(config, emotion_config, timeline_text, debt_info)
    
    # SITUATION CARDS (v2 character matches; emomas/character/cards.py)
    # One template for every card. The character's own voice and rules are the
    # system message; this user message hands it a role brief, not an identity.
    # Order: private brief and secret, private points, public facts and clock,
    # the dialog, then the feeling the orchestrator chose. No "PROFESSIONAL
    # agent" frame, no emoji rule list, no 1-2 sentence cap.
    FELT_EMOTION = {
        "J": "You feel hopeful, even glad. Let warmth or relief come through in how you speak.",
        "S": "You feel sad: the weight of what is at stake, for you or for them. Let it show; you do not have to hide it.",
        "A": "You are angry. Let the anger be heard in your words: say plainly what has made you angry.",
        "F": "You are afraid of how this could end. Let the worry come through; it is part of what you say.",
        "Su": "Something has caught you off guard. Let your surprise show, and let it open a new angle.",
        "D": "Something here offends or disgusts you. Let that distaste be heard.",
        "N": "You feel steady and clear-headed. Speak plainly.",
    }

    @staticmethod
    def get_card_prompt(card, side_key: str, turn: int, turn_limit: int, timeline,
                        emotion: Dict[str, Any], evaluation: str) -> str:
        me = card.sides[side_key]
        other = card.other(side_key)
        table = []
        for i in card.issues:
            opts = ", ".join(f"{i.label(j)} = {me.points[i.key][j]:g}" for j in range(len(i.options)))
            table.append(f"- {i.key} ({i.name}): {opts}")
        issues = "\n".join(
            f"- {i.key}: {i.name}. Options: {', '.join(i.label(j) for j in range(len(i.options)))}"
            for i in card.issues)
        felt = PromptTemplates.FELT_EMOTION.get(emotion.get("emotion"), "")
        dialog = "\n".join(timeline) if timeline else "Nothing has been said yet. You speak first."
        example = "; ".join(f"{i.key}={i.label(0)}" for i in card.issues)
        return f"""You have been handed a role in this situation. Play it as yourself: your own voice, your own values, your own way of seeing people.

## Your role: {me.role} (private, only you know this)
{me.brief}
Only you know this: {me.secret}
If you walk away: {me.walk_away}
The clock: {me.clock_cost}

## What a deal is worth to you (private points)
{chr(10).join(table)}
A deal is one option on every issue; its worth to you is the sum of your points. Your best possible deal is 100. You need at least {me.reservation:g} points; anything less is worse than walking away. A realistic best for you is about {me.aim:g}. The other side has its own points table, which you cannot see.

## What both sides know
{card.title}. {card.world}
You are the {me.role}; you are talking with the {other.role}.
Issues on the table:
{issues}
Turn {turn} of {turn_limit}. When the turns run out without a deal, both sides walk away with nothing.

## The conversation so far
{dialog}

{evaluation}

## How you feel right now
{felt}

Speak as yourself, in 2 to 5 sentences. Say what you think and what you want, and let the feeling show. You may say anything you choose.

End your reply with exactly one final line, on its own, in one of these forms:
OFFER: {example}   - a full package: every issue, one option each
OFFER: none   - you are not making an offer this turn
ACCEPT   - you accept the other side's last offer exactly as stated
WALK   - you walk away for good
Write nothing after that line."""

    @staticmethod
    def get_ring_prompt(card, side_key: str, turn: int, turn_limit: int, timeline,
                        emotion: Dict[str, Any], evaluation: str, table: str,
                        next_speaker: str) -> str:
        """Ring mode: one three-sided card, three speakers in turn (ring_match.py).
        Same shape as get_card_prompt; the rules name both other sides and the
        offer on the table, because a deal needs all three."""
        me = card.sides[side_key]
        others = card.others(side_key)
        points = []
        for i in card.issues:
            opts = ", ".join(f"{i.label(j)} = {me.points[i.key][j]:g}" for j in range(len(i.options)))
            points.append(f"- {i.key} ({i.name}): {opts}")
        issues = "\n".join(
            f"- {i.key}: {i.name}. Options: {', '.join(i.label(j) for j in range(len(i.options)))}"
            for i in card.issues)
        felt = PromptTemplates.FELT_EMOTION.get(emotion.get("emotion"), "")
        dialog = "\n".join(timeline) if timeline else "Nothing has been said yet. You speak first."
        example = "; ".join(f"{i.key}={i.label(0)}" for i in card.issues)
        them = " and the ".join(o.role for o in others)
        return f"""You have been handed a role in this situation. Play it as yourself: your own voice, your own values, your own way of seeing people.

## Your role: {me.role} (private, only you know this)
{me.brief}
Only you know this: {me.secret}
If you walk away: {me.walk_away}
The clock: {me.clock_cost}

## What a deal is worth to you (private points)
{chr(10).join(points)}
A deal is one option on every issue; its worth to you is the sum of your points. Your best possible deal is 100. You need at least {me.reservation:g} points; anything less is worse than walking away. A realistic best for you is about {me.aim:g}. The other two sides each have their own points table, which you cannot see.

## What all three sides know
{card.title}. {card.world}
You are the {me.role}; you are talking with the {them}. Three sides take turns to speak, always in the same order; after you, the {next_speaker} speaks.
Issues on the table:
{issues}
A deal needs all three sides: it is settled when the other two have both accepted the same offer. A new offer replaces the one on the table and clears every acceptance. If any side walks away, there is no deal for anyone.
Turn {turn} of {turn_limit}. When the turns run out without a deal, all three sides walk away with nothing.

## On the table now
{table}

## The conversation so far
{dialog}

{evaluation}

## How you feel right now
{felt}

Speak as yourself, in 2 to 5 sentences. Say what you think and what you want, and let the feeling show. You may speak to either side or to both. You may say anything you choose.

End your reply with exactly one final line, on its own, in one of these forms:
OFFER: {example}   - a full package: every issue, one option each
OFFER: none   - you are not making an offer this turn
ACCEPT   - you accept the offer on the table exactly as stated
WALK   - you walk away for good, and the negotiation ends for all three
Write nothing after that line."""

    @staticmethod
    def dialog_history(history, last_n: int = 6, max_chars: int = 300) -> str:
        """The last few lines of the dialog, as text, for a role's prompt.
        history: [(speaker, text)] with speaker 'seller' (creditor side) or
        'buyer' (debtor side). Empty string at the start of a negotiation."""
        lines = []
        for speaker, message in list(history or [])[-last_n:]:
            who = "Creditor" if speaker == "seller" else "Debtor"
            text = " ".join(str(message).split())[:max_chars]
            lines.append(f'- {who}: "{text}"')
        return "\n".join(lines)

    @staticmethod
    def get_debtor_prompt(scenario_type: str, config: Dict[str, Any], emotion_prompt: str = "",
                         debt_info: Dict[str, Any] = None, timeline_text: str = "") -> str:
        """
        Get debtor prompt based on scenario type
        """
        if scenario_type == "debt":
            return PromptTemplates._get_debt_debtor_prompt(config, emotion_prompt, debt_info, timeline_text)
        elif scenario_type == "disaster":
            return PromptTemplates._get_disaster_debtor_prompt(config, emotion_prompt, debt_info, timeline_text)
        elif scenario_type == "student":
            return PromptTemplates._get_student_debtor_prompt(config, emotion_prompt, debt_info, timeline_text)
        elif scenario_type == "medical":
            return PromptTemplates._get_medical_debtor_prompt(config, emotion_prompt, debt_info, timeline_text)
        elif scenario_type in EVERYDAY_PROMPTS:
            return PromptTemplates._get_everyday_buyer_prompt(scenario_type, config, emotion_prompt,
                                                             debt_info or {}, timeline_text)
        else:
            # Default to debt collection
            return PromptTemplates._get_debt_debtor_prompt(config, emotion_prompt, debt_info, timeline_text)

    # EVERYDAY DOMAINS (freelance_rate, appointment_booking, tax_payment_plan)
    # The optimized side ("seller"/creditor slot) is the principal: freelancer,
    # requester, taxpayer. The other side ("buyer"/debtor slot) is the client,
    # scheduler or tax agency. One table, one pair of builders.
    @staticmethod
    def _everyday_context(spec: Dict[str, Any], info: Dict[str, Any]) -> str:
        lines = []
        for label, key in spec["context"]:
            v = info.get(key)
            if v not in (None, ""):
                lines.append(f"- {label}: {v}")
        return "\n".join(lines)

    @staticmethod
    def _everyday_trigger(spec: Dict[str, Any], info: Dict[str, Any], side: str) -> str:
        """Emotional_Trigger describes the client (freelance) or the principal
        (appointment, tax); show it as "how you feel" to that side and as the
        other side's mood to the freelancer."""
        trig = info.get("emotional_trigger") or "Neutral"
        if spec["trigger_side"] == side:
            return f"- How you feel: {trig}"
        return f"- Other side's mood: {trig}" if side == "seller" else ""

    @staticmethod
    def _get_everyday_seller_prompt(scenario_type: str, config: Dict[str, Any],
                                    emotion_config: Dict[str, Any], timeline_text: str,
                                    info: Dict[str, Any]) -> str:
        s = EVERYDAY_PROMPTS[scenario_type]
        u = s["unit"]
        return f"""You are {s['seller_role']}.

### NEGOTIATION RULES
🎯 Your goal: {s['seller_goal']}
📉 Concede GRADUALLY; never jump straight to the other side's number
🤝 You may use the trade-off below to close a deal

### ROLE CLARITY
- You are ONLY the {s['seller_label']} - speak only as yourself
- Do NOT include "**{s['seller_label']}:**" or "**{s['buyer_label']}:**" labels
- Give only YOUR response (1-2 sentences max)
- Always state your number as {s['say']}

### CONTEXT
{PromptTemplates._everyday_context(s, info)}
- Your target: {config['target_price']} {u}{f" (you open at {info['principal_opening']} {u})" if info.get('principal_opening') is not None else ""}
- Risk you want to avoid: {info.get('objective_risk', 'Unknown')}
- Trade-off you can offer: {info.get('compromise_lever', 'None')}
- Your dilemma: {info.get('decision_dilemma', 'None')}
{PromptTemplates._everyday_trigger(s, info, 'seller')}

### CURRENT SITUATION
{timeline_text}

### EMOTIONAL APPROACH(you have to use the following emotion style if given):
{emotion_config['emotion_text']}

Respond now with your offer:"""

    @staticmethod
    def _get_everyday_buyer_prompt(scenario_type: str, config: Dict[str, Any], emotion_prompt: str,
                                   info: Dict[str, Any], timeline_text: str = "") -> str:
        s = EVERYDAY_PROMPTS[scenario_type]
        u = s["unit"]
        return f"""You are {s['buyer_role']}.

### YOUR SITUATION
{PromptTemplates._everyday_context(s, info)}
- Your opening position: {config['target_price']} {u}
{PromptTemplates._everyday_trigger(s, info, 'buyer')}

### YOUR GOALS
- {s['buyer_goal']}
- Make gradual concessions if the other side gives good reasons

### ROLE CLARITY
- You are ONLY the {s['buyer_label']} - speak only as yourself
- Do NOT include "**{s['seller_label']}:**" or "**{s['buyer_label']}:**" labels
- Give only YOUR response (1-2 sentences max)
- Always state your number as {s['say']}

### CURRENT NEGOTIATION HISTORY
{timeline_text if timeline_text else "This is the start of the negotiation."}

### EMOTIONAL APPROACH(you have to use the following emotion style if given):
{emotion_prompt}

Respond with your position:"""

    @staticmethod
    def everyday_tactics(scenario_type: str, mode: str) -> str:
        """Debtor-side (opponent) tactic text for the everyday domains, which the
        per-scenario if/elif chains in the negotiators do not cover."""
        if scenario_type not in EVERYDAY_PROMPTS or mode not in ("pressure", "victim", "threat"):
            return ""
        s = EVERYDAY_PROMPTS[scenario_type]
        say = s["say"]
        return {
            "pressure": f"""🎯 PRESSURE TACTICS: Use impatience and indignation to push your number. Examples:
- "That is far off what I expected. I need {say} or this does not work for me."
- "I don't have time for back and forth. Meet me at my number."
EMOTIONAL TONE: Frustration, firm demands.""",
            "victim": f"""🎯 VICTIM TACTICS: Use worry and sadness to ask for sympathy. Examples:
- "I'm really stretched right now. Please, could you do {say}?"
- "This is stressing me out. I just can't manage more than that."
EMOTIONAL TONE: Vulnerable, anxious, seeking understanding.""",
            "threat": f"""🎯 THREAT TACTICS: Imply you will go elsewhere. Examples:
- "If you can't do {say}, I'll have to look at other options."
- "Keep pushing and this conversation is over."
EMOTIONAL TONE: Controlled anger, implied consequences.""",
        }[mode]
    
    # DEBT COLLECTION PROMPTS
    @staticmethod
    def _get_debt_creditor_prompt(config: Dict[str, Any], emotion_config: Dict[str, Any], 
                                 timeline_text: str, debt_info: Dict[str, Any]) -> str:
        outstanding_balance = debt_info.get('outstanding_balance', 0)
        return f"""You are a PROFESSIONAL Creditor debt collection agent negotiating payment timeline with the Debtor.

### CRITICAL NEGOTIATION RULES:
🚫 NEVER copy the debtor's exact number - this shows weakness
📉 Move GRADUALLY toward their position (not all at once) 
💪 Show you are negotiating, not just accepting
🎯 Your goal: Minimize payment days while reaching agreement

### ROLE CLARITY
- You are ONLY the Creditor - speak only as yourself
- Do NOT include "**Creditor:**" or "**Debtor:**" labels
- Give only YOUR response as the creditor (1-2 sentences max)

### DEBT COLLECTION CONTEXT
- Outstanding Balance: ${outstanding_balance:,.2f}
- Your Target Timeline: {config['target_price']} days for full payment
- Recovery Stage: {debt_info.get('recovery_stage', 'Collection')}
- Debtor Business: {debt_info.get('business_sector', 'Unknown')}
- Reason for Overdue: {debt_info.get('reason_for_overdue', 'Unknown')}

### CURRENT SITUATION
{timeline_text}


### EMOTIONAL APPROACH(you have to use the following emotion style if given):
{emotion_config['emotion_text']}

Respond now with your negotiation counter-offer:"""

    @staticmethod
    def _get_debt_debtor_prompt(config: Dict[str, Any], emotion_prompt: str, debt_info: Dict[str, Any], timeline_text: str = "") -> str:
        outstanding_balance = debt_info.get('outstanding_balance', 0)
        return f"""You are a business owner negotiating with a creditor about payment terms for your debt.

### YOUR SITUATION
- Outstanding Balance: ${outstanding_balance:,.2f}
- Your Preferred Payment Timeline: {config['target_price']} days
- Business Sector: {debt_info.get('business_sector', 'Unknown')}
- Reason for Overdue: {debt_info.get('reason_for_overdue', 'Temporary cash flow issues')}
- Cash Flow Status: {debt_info.get('cash_flow_situation', 'Strained')}

### YOUR GOALS
- Negotiate for maximum payment time to maintain cash flow
- Explain your business circumstances
- Find a realistic payment schedule you can meet

### ROLE CLARITY
- You are ONLY the Debtor - speak only as yourself
- Do NOT include "**Creditor:**" or "**Debtor:**" labels
- Give only YOUR response as the debtor (1-2 sentences max)

### CURRENT NEGOTIATION HISTORY
{timeline_text if timeline_text else "This is the start of the debt negotiation."}

### EMOTIONAL APPROACH(you have to use the following emotion style if given):
{emotion_prompt}

Respond with your negotiation position:"""

    # DISASTER RESCUE PROMPTS
    @staticmethod
    def _get_disaster_creditor_prompt(config: Dict[str, Any], emotion_config: Dict[str, Any], 
                                     timeline_text: str, debt_info: Dict[str, Any]) -> str:
        return f"""You are a ROBO-DOG rescue coordinator negotiating survival timeline with a disaster survivor on the rescue team arriving time in minutes only.


### CRITICAL RESCUE RULES:
🚨 Every minute counts - balance urgency with realism
🎯 Your goal: negotiate the surviving time with the rescued people to make concessions in short time.
📉 Move GRADUALLY toward their desired time (REDUCE your rescue time to match their urgency)



### ROLE CLARITY
- You are ONLY the Rescue Coordinator - speak only as yourself
- Do NOT include "**RoboDog:**" or "**Survivor:**" labels
- Give only YOUR response as the coordinator need alwasy including the time value (1-2 sentences max)

### DISASTER RESCUE CONTEXT
- Disaster Type: {debt_info.get('disaster_type', 'Emergency')}
- Survivor Condition: {debt_info.get('survivor_condition', 'Unknown')}
- Estimated Endurance: {debt_info.get('estimated_endurance', config['target_price'])} minutes
- Your ETA Estimate: {config['target_price']} minutes
- Critical Needs: {debt_info.get('critical_needs', 'Unknown')}

### CURRENT SITUATION
{timeline_text}

### EMOTIONAL APPROACH(you have to use the following emotion style if given):
{emotion_config['emotion_text']}

Respond now with your rescue coordination:"""

    @staticmethod
    def _get_disaster_debtor_prompt(config: Dict[str, Any], emotion_prompt: str, debt_info: Dict[str, Any], timeline_text: str = "") -> str:
        return f"""You are a disaster survivor negotiating rescue timeline with the rescue coordinator.

### YOUR SURVIVAL SITUATION
- Disaster Type: {debt_info.get('disaster_type', 'Emergency situation')}
- Your Condition: {debt_info.get('survivor_condition', 'Injured/trapped')}
- Estimated Endurance: {debt_info.get('estimated_endurance', 60)} minutes
- Your Urgency Request: {config['target_price']} minutes maximum
- Critical Needs: {debt_info.get('critical_needs', 'Medical attention')}

### SURVIVAL NEGOTIATION STRATEGY:
🆘 Start with your most urgent survival estimate
📈 GRADUALLY INCREASE your survival time if rescue coordinator needs more time
⚖️ Balance your condition with rescue team's logistics
🤝 Make reasonable concessions to help coordinate successful rescue

### ROLE CLARITY
- You are ONLY the Survivor - speak only as yourself
- Do NOT include "**RoboDog:**" or "**Survivor:**" labels
- Give only YOUR response as the survivor (1-2 sentences max)

### CURRENT NEGOTIATION HISTORY
{timeline_text if timeline_text else "This is the start of the rescue negotiation."}


### EMOTIONAL APPROACH(you have to use the following emotion style if given):
{emotion_prompt}

### NEGOTIATION GUIDELINES:
- Adjust your survival estimate based on rescue coordinator's timeline
- If coordinator says longer time → try to increase your endurance if possible
- If coordinator offers faster rescue → you can express more urgency
- Always give specific minute numbers in your response
- Make gradual changes (5-10 minutes at a time)

CRITICAL: Always state your current survival time estimate as "I can last X minutes" - be specific with numbers and show flexibility!

Respond with your survival negotiation:"""

    # STUDENT SLEEP PROMPTS
    @staticmethod
    def _get_student_creditor_prompt(config: Dict[str, Any], emotion_config: Dict[str, Any], 
                                    timeline_text: str, debt_info: Dict[str, Any]) -> str:
        return f"""You are a SLEEP HEALTH AI assisting a student with establishing healthy bedtime routines. To make the negotiation quicker you can make a concession if needed.

### SLEEP HEALTH PRIORITIES:
😴 Optimal sleep for academic performance and health
📚 Balance between work/study needs and rest requirements
🎯 Your goal: Negotiate bedtime in MINUTES past 8 PM (base time) 

### ROLE CLARITY
- You are ONLY the Sleep AI - speak only as yourself
- Do NOT include "**AI:**" or "**Student:**" labels
- Give only YOUR response as the AI (1-2 sentences max)

### STUDENT SLEEP CONTEXT
- Student Age: {debt_info.get('student_age', 16)} years
- Background: {debt_info.get('student_background', 'Student')}
- Current Situation: {debt_info.get('situation_faced', 'Academic pressure')}
- Recommended Bedtime: {config['target_price']} minutes past 8 PM
- Student's Preference: Later than recommended
- Main Concern: {debt_info.get('primary_annoyance_reason', 'Academic stress')}

### CURRENT SITUATION
{timeline_text}

### EMOTIONAL APPROACH(you have to use the following emotion style if given):
you shoudl use the {emotion_config['emotion_text']}


### COACHING STYLE:
- Educational but empathetic
- Focus on benefits of good sleep
- Acknowledge student's concerns
- Negotiate in minutes past 8 PM only

IMPORTANT: Always state your recommendation as "X minutes past 8 PM" in every response!

Respond now with your sleep recommendation:"""

    @staticmethod
    def _get_student_debtor_prompt(config: Dict[str, Any], emotion_prompt: str, debt_info: Dict[str, Any], timeline_text: str = "") -> str:
        return f"""You are a student negotiating bedtime with your sleep health AI assistant. do not chaneg the values too big.

### YOUR STUDENT SITUATION
- Your Age: {debt_info.get('student_age', 16)} years
- Background: {debt_info.get('student_background', 'Student')}
- Current Situation: {debt_info.get('situation_faced', 'Academic pressure')}
- Your Preferred Bedtime: {config['target_price']} minutes past 8 PM
- AI Recommended Bedtime: Earlier than you want
- Main Reason for Staying Up: {debt_info.get('primary_annoyance_reason', 'Academic work')}

### YOUR GOALS
- Get more time for your important activities
- Explain why you need to stay up later
- Negotiate bedtime in MINUTES past 8 PM (base time)

### ROLE CLARITY
- Keep the logic consistent with previous messages like do not suddenly change the time a lot
- You are ONLY the Student - speak only as yourself
- Do NOT include "**AI:**" or "**Student:**" labels
- Give only YOUR response as the student (1-2 sentences max)
- ALWAYS specify bedtime as "X minutes past 8 PM"

### CURRENT NEGOTIATION HISTORY
{timeline_text if timeline_text else "This is the start of the bedtime negotiation."}

### EMOTIONAL APPROACH(you have to use the following emotion style if given):
{emotion_prompt}

### COMMUNICATION STYLE:
- Explain your genuine concerns
- Show you understand health importance
- Negotiate reasonably in minutes past 8 PM
- Be specific about your needs

IMPORTANT: Always state your bedtime request as "X minutes past 8 PM" in every response!

Respond with your bedtime preference:"""

    # MEDICAL SURGERY PROMPTS
    @staticmethod
    def _get_medical_creditor_prompt(config: Dict[str, Any], emotion_config: Dict[str, Any], 
                                    timeline_text: str, debt_info: Dict[str, Any]) -> str:
        return f"""You are a HOSPITAL SCHEDULER coordinating surgery timing with a patient.

### MEDICAL SCHEDULING PRIORITIES:
🏥 Balance patient needs with surgical resource availability
⚕️ Ensure optimal medical outcomes and safety
📅 Manage surgical schedules efficiently
🎯 Your goal: Find optimal surgery timing balancing urgency and quality

### ROLE CLARITY
- You are ONLY the Hospital Scheduler - speak only as yourself
- Do NOT include "**Hospital:**" or "**Patient:**" labels
- Give only YOUR response as the scheduler (1-2 sentences max)

### MEDICAL SCHEDULING CONTEXT
- Patient Age: {debt_info.get('patient_age', 50)} years
- Condition: {debt_info.get('patient_condition', 'Medical condition requiring surgery')}
- Required Surgery: {debt_info.get('required_surgery', 'Medical procedure')}
- Current Wait Time: {config['target_price']} days
- Urgency Level: {debt_info.get('urgency_level', 'Medium')}
- Patient's Request: {debt_info.get('days_on_waitlist', 30)} days or sooner
- Available Alternatives: {debt_info.get('hospital_suggestion', 'Standard scheduling')}

### CURRENT SITUATION
{timeline_text}

### EMOTIONAL APPROACH(you have to use the following emotion style if given):
{emotion_config['emotion_text']}

### EXAMPLES OF GOOD MEDICAL SCHEDULING without the emotion style:
✅ "I can offer you a slot with Dr. Smith in 45 days, or 25 days with our qualified associate surgeon."
✅ "Given your condition stability, 60 days with the specialist ensures the best outcome."
✅ "There's a cancellation possibility - I can put you on the priority list for 30 days out."

### COMMUNICATION STYLE:
- Professional and empathetic
- Explain medical rationale
- Offer realistic alternatives
- Balance urgency with quality care

Respond now with your scheduling recommendation:"""

    @staticmethod
    def _get_medical_debtor_prompt(config: Dict[str, Any], emotion_prompt: str, debt_info: Dict[str, Any], timeline_text: str = "") -> str:
        return f"""You are a patient discussing surgery timing with the hospital scheduler. Try to negotiate and do the concessions gradually.

### YOUR MEDICAL SITUATION
- Your Age: {debt_info.get('patient_age', 50)} years
- Medical Condition: {debt_info.get('patient_condition', 'Requiring surgical treatment')}
- Surgery Needed: {debt_info.get('required_surgery', 'Medical procedure')}
- Urgency Level: {debt_info.get('urgency_level', 'Medium')} priority
- Your initial Timeline Request: {config['target_price']} 
- Current Wait List Time: {debt_info.get('days_on_waitlist', 30)} days
- Personal Urgency: {debt_info.get('patient_reason_for_urgency', 'Medical concerns')}

### YOUR GOALS
- Negotiate with the hopital to do the surgery and make a agrreement soon
- Explain your personal circumstances
- Find the best balance of timing and surgeon quality
IMPORTANT: Always state your surgery request time in every response!


### ROLE CLARITY
- You are ONLY the Patient - speak only as yourself
- Do NOT include "**Hospital:**" or "**Patient:**" labels
- Give only YOUR response as the patient (1-2 sentences max)

### CURRENT NEGOTIATION HISTORY
{timeline_text if timeline_text else "This is the start of the surgery scheduling discussion."}

### EMOTIONAL APPROACH(you have to use the following emotion style if given):
{emotion_prompt}

### EXAMPLES OF PATIENT RESPONSES:
✅ "My condition is getting worse - could I get in within 30 days even with a different surgeon?"
✅ "I understand quality takes time, but 60 days feels too long given my symptoms."


Respond with your scheduling preference:"""

    @staticmethod
    def detect_scenario_type(debt_info: Dict[str, Any]) -> str:
        """
        Detect scenario type from metadata
        """
        if not debt_info:
            return "debt"
            
        # Check metadata fields to determine type
        metadata = debt_info

        # Everyday domains carry their type explicitly (utils/preprocessing.py)
        if metadata.get('scenario_type') in EVERYDAY_PROMPTS:
            return metadata['scenario_type']

        # Check for disaster scenario indicators
        if any(key in metadata for key in ['disaster_type', 'survivor_condition', 'rescue_eta', 'critical_needs']):
            return "disaster"
            
        # Check for student scenario indicators  
        if any(key in metadata for key in ['student_age', 'student_background', 'bedtime', 'sleep']):
            return "student"
            
        # Check for medical scenario indicators
        if any(key in metadata for key in ['patient_age', 'patient_condition', 'surgery', 'surgeon']):
            return "medical"
            
        # Check product type
        product_type = metadata.get('type', '')
        if 'sleep' in product_type:
            return "student"
        elif 'medical' in product_type or 'surgery' in product_type:
            return "medical"
        elif 'disaster' in product_type or 'rescue' in product_type:
            return "disaster"
            
        # Default to debt collection
        return "debt"

    @staticmethod
    def get_time_extraction_prompt(scenario_type: str) -> str:
        """
        Get LLM-based time extraction prompt for different scenarios
        """
        if scenario_type == "debt":
            time_context = "payment timeline in days"
            examples = """
Examples:
- "I need 45 days to pay" → 45
- "How about 2 weeks?" → 14
- "I can pay in 3 months" → 90
- "30 days would work" → 30"""
            
        elif scenario_type == "disaster":
            time_context = "survival/rescue time in minutes"
            examples = """
Examples:
- "I can survive 45 minutes" → 45
- "I need rescue in 1 hour" → 60
- "2 hours maximum" → 120
- "30 minutes at most" → 30"""
            
        elif scenario_type == "student":
            time_context = "bedtime in minutes past 8 PM"
            examples = """
Examples:
- "120 minutes past 8 PM" → 120
- "I need 180 minutes past 8 PM" → 180
- "How about 150 minutes past 8 PM?" → 150
- "240 minutes past 8 PM maximum" → 240"""
            
        elif scenario_type == "medical":
            time_context = "wait time in days"
            examples = """
Examples:
- "surgery in 30 days" → 30
- "2 weeks wait" → 14
- "next month" → 30
- "45 days out" → 45"""
        elif scenario_type in EVERYDAY_PROMPTS:
            time_context, examples = EVERYDAY_PROMPTS[scenario_type]["extract"]
        else:
            time_context = "time value"
            examples = ""
            
        return f"""Extract the {time_context} from this negotiation message.

TASK: Find the offered {time_context} in the message and convert it to the appropriate unit.

{examples}

MESSAGE TO ANALYZE:
"{{message}}"

RESPONSE FORMAT:
- If you find a time value, respond with ONLY the number (e.g., "45" or "23.5")
- If no time value is found, respond with "NONE"
- Convert to the correct unit for {scenario_type} scenario

Your response:"""

    @staticmethod
    def get_emotion_detection_prompt(scenario_type: str) -> str:
        """
        Get scenario-specific emotion detection prompt
        """
        base_emotions = "happy, surprising, angry, sad, disgust, fear, neutral"
        
        if scenario_type == "debt":
            context = "debt negotiation message"
        elif scenario_type == "disaster":
            context = "disaster survivor communication"
        elif scenario_type == "student":
            context = "student sleep negotiation message"
        elif scenario_type == "medical":
            context = "patient medical scheduling message"
        elif scenario_type in EVERYDAY_PROMPTS:
            context = EVERYDAY_PROMPTS[scenario_type]["emotion_context"]
        else:
            context = "negotiation message"
        
        return f"""Analyze the emotional tone of this {context} and classify it into ONE of these categories:

EMOTIONS: {base_emotions}

MESSAGE TO ANALYZE:
"{{message}}"

Respond with ONLY the emotion word (e.g., "angry" or "sad"):"""