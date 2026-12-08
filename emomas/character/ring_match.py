"""
Ring mode: one three-way negotiation per round (Addi, 2026-12-07).

Instead of three two-party matches (C-B, B-A, A-C), a round is ONE situation
card with THREE sides, and the speaker rotates around the ring every turn:
C -> B -> A -> C -> ... ("the arrow marked 'no, the other side takes its turn'
swaps from B to C, or C to A, and runs the full pipeline for each of them;
that's the loop that makes it round"). The ring's first slot plays the card's
`opener` side, the second `responder`, the third `third` (cards.py).

Each turn of side S runs the same full pipeline as a two-party card match
(card_match.py), from S's own state only:
  1. S privately reads every line the other two said since S last spoke
     (manipulation posterior; their offers valued in S's own points table)
  2. S reads the emotion of the side that spoke just before it (stateless call)
  3. S's own Bayesian model picks S's emotion; gap = the points S gives up
     between its own last offer and the offer it is answering, in S's table
  4. S retrieves its own notes
  5. one stateless call: system = character + notes, user = ring prompt

The three-way rule (deal / walk / clock):
  - THE TABLE holds at most one offer: the latest package anyone proposed,
    who proposed it, and who has accepted it since.
  - OFFER: <package> puts a new offer on the table and clears every
    acceptance. Offering exactly the package already on the table (someone
    else's) counts as accepting it.
  - ACCEPT accepts the offer on the table. With no offer on the table, or
    with one's own offer on it, there is nothing to accept
    ("accept_without_offer", changes nothing).
  - OFFER: none / an unreadable move change nothing; acceptances stand.
  - DEAL: the moment both other sides have accepted the offer on the table.
    No two-side deals: every package settles every issue for all three.
  - WALK by any side ends the negotiation for all three: no deal.
  - CLOCK: the card's turn limit (a multiple of 3, so every side speaks
    equally often); --max-turns is rounded up to a multiple of 3. No deal
    when it runs out.
Scoring and learning are per side and unchanged: verifier_score gives each
side R = clip(O_i, -1, 1) * (1 - m) from its own points and its own lines (no
deal = 0), and learn() updates each side's own model and wins from its own R
only (card_match.verifier_score / learn, which take any number of seats).
"""

import time
from typing import Callable, Dict, List, Optional

from llm import time_parse
from llm.prompt_templates import PromptTemplates

from .card_match import (DIALOG_LINES, MAX_TOKENS, RELAY_PROSE_CHARS, SCENARIO_TYPE, learn,
                         parse_card_move, verifier_score)
from . import reflection
from .cards import Card, CardError
from .match import OPP_MANIP_THRESHOLD, OPP_MANIP_WINDOW, Side
from .perception import pressure_words, read_counterpart
from .speech import speech_card

# The paper's role names (characters' role_overrides are keyed by them): the
# opener keeps "creditor"; both other sides answer it, as the "debtor" did.
PAPER_ROLE = {"opener": "creditor", "responder": "debtor", "third": "debtor"}


def ring_turn_limit(card: Card, max_turns: Optional[int] = None) -> int:
    """The card's clock, or --max-turns rounded UP to a multiple of the number
    of sides, so every side gets the same number of turns."""
    if not max_turns:
        return card.turns
    n = card.parties
    return ((max_turns + n - 1) // n) * n


def relay_text(card: Card, entry: Dict) -> str:
    """What the others see: the prose, then the move as structured data."""
    tag = {"offer": f"(offers: {card.describe(entry.get('package'))})",
           "accept": "(accepts the offer on the table)", "walk": "(walks away)"}.get(entry["move"], "(no offer)")
    if entry["move"] == "offer" and entry.get("supports"):
        tag = f"(offers the same: {card.describe(entry.get('package'))})"
    prose = entry["text"]
    if len(prose) > RELAY_PROSE_CHARS:
        prose = prose[:RELAY_PROSE_CHARS].rstrip() + "..."
    return f"{prose} {tag}".strip()


def table_text(card: Card, table: Optional[Dict], me: str) -> str:
    """The offer on the table, as every side sees it (public)."""
    if not table:
        return "No offer is on the table yet."
    by = "you" if table["by"] == me else f"the {card.sides[table['by']].role}"
    acc = [("you" if k == me else f"the {card.sides[k].role}") for k in table["accepted"]]
    need = [("you" if k == me else f"the {card.sides[k].role}")
            for k in card.keys if k != table["by"] and k not in table["accepted"]]
    return (f"Offer by {by}: {card.describe(table['package'])}. "
            f"Accepted so far by: {', '.join(acc) if acc else 'nobody'}. "
            f"Still needed: {', '.join(need)}.")


def _last_package(history: List[Dict], key: str) -> Optional[Dict[str, int]]:
    for t in reversed(history):
        if t.get("side") == key and t.get("package"):
            return t["package"]
    return None


def _last_other_package(history: List[Dict], key: str) -> Optional[Dict[str, int]]:
    for t in reversed(history):
        if t.get("side") != key and t.get("package"):
            return t["package"]
    return None


def evaluation_line(card: Card, me, read: Dict, pressure: Optional[float],
                    mine: Optional[Dict[str, int]], theirs: Optional[Dict[str, int]],
                    theirs_by: Optional[str]) -> str:
    """One private line, from this side's own state only."""
    if read["label"] == "none":
        how = "nobody has spoken yet"
    elif read["label"] == "unparsed":
        how = "I could not read the last speaker's emotion"
    else:
        how = f"the last speaker sounds {read['label']}"
        if read.get("confidence") is not None:
            how += f" ({read['confidence']:.0%} sure)"
        if read.get("second") and read["second"][1] >= 0.15:
            how += f", with some {read['second'][0]} ({read['second'][1]:.0%})"
    if theirs is None:
        stand = f"I need at least {me.reservation:g} points; I am aiming for {me.aim:g}"
    else:
        t = me.score(theirs)
        rel = "above" if t >= me.reservation else "below"
        who = f"the {card.sides[theirs_by].role}'s" if theirs_by else "the latest"
        stand = (f"{who} offer is worth {t:g} points to me, {rel} my floor of {me.reservation:g}"
                 + (f"; my own last offer was worth {me.score(mine):g}" if mine else ""))
    return (f"Private read (only you see this): {how}; pressure: {pressure_words(pressure)}. "
            f"Where I stand: {stand}.")


def play_ring_match(card: Card, seats: Dict[str, Side], chat, match_id: str,
                    on_turn: Optional[Callable[[Dict], None]] = None,
                    max_turns: Optional[int] = None) -> Dict:
    """Play one three-sided card. `seats` maps the card's side keys (opener,
    responder, third) to Sides; they speak in that order, round and round."""
    if card.parties != 3 or set(seats) != set(card.keys):
        raise CardError(f"{card.id}: ring mode needs a three-sided card and three seats "
                        f"(card has {list(card.sides)}, seats {sorted(seats)})")
    order = list(card.keys)
    for key in order:
        cs = card.sides[key]
        seats[key].start(PAPER_ROLE[key], cs.target, cs.direction)
    turns = ring_turn_limit(card, max_turns)
    history: List[Dict] = []
    timeline: List[str] = []          # what every side sees: lines + world events
    events_fired: List[Dict] = []
    moves: Dict[str, int] = {}
    table: Optional[Dict] = None      # {"package", "by", "accepted": [keys]}
    offers_made = 0
    agreed: Optional[Dict[str, int]] = None
    walked_by = None
    last_spoke = {k: 0 for k in order}
    t0 = time.time()

    for turn in range(1, turns + 1):
        for text in card.events_at(turn):
            timeline.append(f"- [The world] {text}")
            events_fired.append({"turn": turn, "text": text})
        key = order[(turn - 1) % len(order)]
        nxt = order[turn % len(order)]
        me, cs = seats[key], card.sides[key]
        opp = history[-1] if history else None
        mine = _last_package(history, key)
        if table and table["by"] != key:
            theirs, theirs_by = table["package"], table["by"]
        else:
            theirs = _last_other_package(history, key)
            theirs_by = next((h["side"] for h in reversed(history)
                              if h["side"] != key and h.get("package")), None)
        # 1. private read of every line the others said since I last spoke
        for h in history[last_spoke[key]:]:
            if h["side"] != key:
                me.opp_read.observe(h["text"], cs.score(h["package"]) if h.get("package") else None,
                                    cs.score(mine) if mine else None)
        recent = me.opp_read.line_posteriors[-OPP_MANIP_WINDOW:]
        opp_manip = bool(recent) and sum(recent) / len(recent) >= OPP_MANIP_THRESHOLD
        pressure = round(sum(recent) / len(recent), 3) if recent else None
        # 2. emotion of the side that spoke just before me
        read = read_counterpart(chat, opp["text"] if opp else "", SCENARIO_TYPE)
        # 3. own Bayesian emotion choice; gap in my own points
        gap = abs(cs.score(mine) - cs.score(theirs)) if (mine and theirs) else 0.0
        emo = me.model.select_emotion({
            "round": len(me.emotions) + 1, "debtor_emotion": read["model_input"],
            "current_emotion": me.emotions[-1] if me.emotions else "neutral",
            "gap_size": gap, "gap_known": bool(mine and theirs), "target_value": cs.target,
            "gap_large": time_parse.gap_is_large(gap, cs.target),
            "scenario_type": SCENARIO_TYPE, "opp_manip": opp_manip,
            "debt_amount": card.stake})
        me.emotions.append(emo["emotion"])
        # 4. own notes for this moment
        query = (f"I am the {cs.role}. {card.title}: {card.world[:200]} "
                 + (f'The {opp["role"]} said: "{opp["text"][:200]}". ' if opp else "Opening move. ")
                 + f"My emotion now: {emo['emotion_name']}.")
        # 4b. own past reflections for this moment (earlier matches only; LightMem)
        qvec = me.retriever.embedder.embed_query(query) if me.reflections is not None else None
        notes = me.retriever.search(query, me.k, qvec=qvec)
        past = me.reflections.recall(query, match_id, qvec=qvec) if me.reflections is not None else []
        # 5. one stateless call
        evaluation = evaluation_line(card, cs, read, pressure, mine, theirs, theirs_by)
        evaluation += reflection.render(past)
        user = PromptTemplates.get_ring_prompt(
            card, key, turn, turns, timeline[-DIALOG_LINES:], emo, evaluation,
            table_text(card, table, key), card.sides[nxt].role)
        system = me.character.system_message(notes, PAPER_ROLE[key], me.operator_messages)
        raw, info = chat.complete(system, user, temperature=emo.get("temperature", 0.7),
                                  max_tokens=MAX_TOKENS)
        text, move, pkg = parse_card_move(card, raw)
        supports = False
        # the three-way table rule
        if move == "accept":
            if not table or table["by"] == key:
                move, pkg = "accept_without_offer", None
            elif cs.score(table["package"]) < cs.reservation:
                # never sign a deal below one's own floor: the accept is refused
                move, pkg = "accept_below_floor", dict(table["package"])
            else:
                pkg = dict(table["package"])
                if key not in table["accepted"]:
                    table["accepted"].append(key)
        elif move == "offer":
            if (table and pkg == table["package"] and table["by"] != key
                    and cs.score(pkg) < cs.reservation):
                # re-offering the table package = accepting it; same floor rule
                move = "accept_below_floor"
            elif table and pkg == table["package"]:
                supports = table["by"] != key
                if supports and key not in table["accepted"]:
                    table["accepted"].append(key)
            else:
                table = {"package": dict(pkg), "by": key, "accepted": []}
                offers_made += 1
        moves[move] = moves.get(move, 0) + 1
        last_spoke[key] = len(history) + 1
        entry = {"turn": turn, "side": key, "role": cs.role, "paper_role": PAPER_ROLE[key],
                 "node": me.node_id, "character": me.character.character_id,
                 "text": text, "raw": raw, "move": move, "package": pkg, "supports": supports,
                 "offer": card.describe(pkg) if pkg else None,
                 "points": cs.score(pkg) if pkg else None,
                 "table": ({"package": dict(table["package"]), "by": table["by"],
                            "accepted": list(table["accepted"])} if table else None),
                 "emotion": emo["emotion"], "emotion_name": emo["emotion_name"],
                 "emotion_confidence": round(float(emo.get("confidence", 0.0)), 3),
                 "calibration": emo.get("calibration"),
                 "speech_card": speech_card(text, emo),
                 "transition": emo.get("transition"),
                 "followed_agents": [a["agent"] for a in emo.get("agent_predictions", [])
                                     if a.get("target") == emo["emotion"]],
                 "agent_predictions": emo.get("agent_predictions", []),
                 "context_key": emo.get("context_key"),
                 "temperature": round(float(emo.get("temperature", 0.7)), 3),
                 "opp_emotion": read["label"], "opp_read": read,
                 "opp_manip_read": pressure, "evaluation": evaluation,
                 "notes": [{"title": n.title, "score": round(n.score, 3)} for n in notes],
                 "recalled": [{"id": h.id, "kind": h.meta.get("kind"), "match": h.meta.get("match_id"),
                               "score": round(h.score, 3)} for h in past],
                 "operator_messages": len(me.operator_messages),
                 "system_chars": len(system), "cache": info}
        history.append(entry)
        if me.reflections is not None:
            me.reflections.note_turn(card, key, entry)
        timeline.append(f"- {cs.role}: \"{' '.join(relay_text(card, entry).split())}\"")
        if on_turn:
            on_turn(entry)
        if move == "walk":
            walked_by = key
            break
        if table and set(table["accepted"]) == set(order) - {table["by"]}:
            agreed = dict(table["package"])
            break

    result = {"match_id": match_id, "mode": "ring", "card": card.id, "family": card.family,
              "tier": card.tier, "scenario_id": card.id,
              **{k: seats[k].node_id for k in order},
              "ring": [seats[k].node_id for k in order],
              "cast": {k: seats[k].character.owner() for k in order},
              "roles": {k: card.sides[k].role for k in order},
              "agreement": agreed is not None, "package": agreed,
              "agreed": card.describe(agreed) if agreed else None,
              "proposed_by": table["by"] if agreed else None,
              "points": {k: card.sides[k].score(agreed) for k in order} if agreed else None,
              "walked_by": walked_by, "turns": len(history), "turn_limit": turns,
              "offers": offers_made, "events": events_fired, "moves": moves,
              "seconds": round(time.time() - t0, 1), "transcript": history}
    result["scores"] = verifier_score(card, result, seats)
    for key in order:
        learn(card, key, seats[key], result)
        if seats[key].reflections is not None:
            seats[key].reflections.close_match(card, key, result)
    return result
