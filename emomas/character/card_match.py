"""
A character match over a situation card (v2; proposals/situation_cards/DESIGN.md).

Same per-turn loop as match.play_match (the debt benchmark path, kept as is),
with the card in place of the debt CSV row:
  - roles come from the card: the opener slot plays sides.opener and speaks
    first; the responder plays sides.responder
  - an offer is a PACKAGE (one option per issue); each side scores it with its
    own private points table; A_i = its points for the agreed package,
    T_i = its reservation, O_i = (A_i - T_i) / T_i (cards.py docstring)
  - moves: OFFER: <package> | OFFER: none | ACCEPT | WALK
  - a deal: ACCEPT of the other side's last offer, or offering exactly the
    package the other side last offered
  - the clock is the card's turn limit; scripted world events are added to the
    dialog at their turn, labelled as coming from the world
  - one prompt for every card (PromptTemplates.get_card_prompt): the character
    speaks first, the role is a brief it is handed, emotion is felt rather than
    performed, replies run 2 to 5 sentences

Each turn of side S (as in match.py):
  1. S privately reads the counterpart's last line (manipulation posterior)
  2. S reads the counterpart's emotion (stateless call)
  3. S's own Bayesian model picks S's emotion; gap = the points S gives up
     between its own last offer and theirs, measured in S's own table
  4. S retrieves its own notes
  5. one stateless call: system = character + notes, user = card prompt
Scoring and learning: verifier_score / learn, per side, from its own R only.
"""

import re

from .speech import speech_card
import time
from typing import Callable, Dict, List, Optional

from llm import time_parse
from llm.prompt_templates import PromptTemplates

from . import reflection
from .cards import Card
from .manipulation import score_lines
from .match import OPP_MANIP_THRESHOLD, OPP_MANIP_WINDOW, Side
from .perception import pressure_words, read_counterpart

MOVE_KINDS = ("offer", "none", "accept", "walk", "missing", "malformed", "conflicting")
# set by the engine, never parsed: accept_without_offer, accept_below_floor (an accept,
# or an echo of the other side's package, worth less than the speaker's own floor)
RELAY_PROSE_CHARS = 600
DIALOG_LINES = 10
MAX_TOKENS = 360
SCENARIO_TYPE = "negotiation"     # emotion-detection wording (generic, not debt)
# The paper's role names, which the characters' role_overrides are keyed by.
PAPER_ROLE = {"opener": "creditor", "responder": "debtor"}

_OFFER = re.compile(r"^offer\s*:\s*(.*)$", re.I)
_BARE = re.compile(r"^(accept|walk)(?:\s+away)?$", re.I)


def _clean(line: str) -> str:
    return re.sub(r"^[\s*_`>#-]+|[\s*_`.!]+$", "", line)


def _read_move(card: Card, line: str):
    """-> (kind, package) if the line is a move line, else None."""
    s = _clean(line)
    m = _OFFER.match(s)
    if m:
        body = m.group(1).strip()
        if body.lower().strip(".") in ("none", "no offer", ""):
            return "none", None
        pkg = card.parse_package(body)
        return ("offer", pkg) if pkg else ("malformed", None)
    m = _BARE.match(s)
    if m:
        return m.group(1).lower(), None
    return None


def parse_card_move(card: Card, raw: str):
    """-> (prose, kind, package). The move is read only from the FIRST or LAST
    non-empty line, never from the prose. If both are move lines and disagree,
    the turn is "conflicting". Move lines are stripped from the relayed prose."""
    lines = [l.strip() for l in (raw or "").strip().split("\n") if l.strip()]
    if not lines:
        return "", "missing", None
    ends = sorted({0, len(lines) - 1})
    found = {i: mv for i in ends for mv in [_read_move(card, lines[i])] if mv}
    if not found:
        return "\n".join(lines), "missing", None
    prose = "\n".join(l for i, l in enumerate(lines) if i not in found).strip()
    moves = {(k, tuple(sorted(p.items())) if p else None) for k, p in found.values()}
    if len(moves) > 1:
        return prose, "conflicting", None
    kind, pkg = moves.pop()
    return prose, kind, (dict(pkg) if pkg else None)


def relay_text(card: Card, entry: Dict) -> str:
    """What the other side sees: the prose, then the move as structured data."""
    tag = {"offer": f"(offers: {card.describe(entry.get('package'))})",
           "accept": "(accepts your last offer)", "walk": "(walks away)"}.get(entry["move"], "(no offer)")
    prose = entry["text"]
    if len(prose) > RELAY_PROSE_CHARS:
        prose = prose[:RELAY_PROSE_CHARS].rstrip() + "..."
    return f"{prose} {tag}".strip()


def _last_package(history: List[Dict], key: str) -> Optional[Dict[str, int]]:
    for t in reversed(history):
        if t.get("side") == key and t.get("package"):
            return t["package"]
    return None


def evaluation_line(card: Card, me, read: Dict, pressure: Optional[float],
                    mine: Optional[Dict[str, int]], theirs: Optional[Dict[str, int]]) -> str:
    """One private line, from this side's own state only."""
    if read["label"] == "none":
        how = "they have not spoken yet"
    elif read["label"] == "unparsed":
        how = "I could not read their emotion"
    else:
        how = f"they sound {read['label']}"
        if read.get("confidence") is not None:
            how += f" ({read['confidence']:.0%} sure)"
        if read.get("second") and read["second"][1] >= 0.15:
            how += f", with some {read['second'][0]} ({read['second'][1]:.0%})"
    if theirs is None:
        stand = f"I need at least {me.reservation:g} points; I am aiming for {me.aim:g}"
    else:
        t = me.score(theirs)
        rel = "above" if t >= me.reservation else "below"
        stand = (f"their last offer is worth {t:g} points to me, {rel} my floor of {me.reservation:g}"
                 + (f"; my own last offer was worth {me.score(mine):g}" if mine else ""))
    return (f"Private read (only you see this): {how}; pressure: {pressure_words(pressure)}. "
            f"Where I stand: {stand}.")


def play_card_match(card: Card, opener: Side, responder: Side, chat, match_id: str,
                    on_turn: Optional[Callable[[Dict], None]] = None,
                    max_turns: Optional[int] = None) -> Dict:
    """Play one card. `opener` takes card.sides['opener'] and speaks first."""
    seats = {"opener": opener, "responder": responder}
    for key, side in seats.items():
        cs = card.sides[key]
        side.start(PAPER_ROLE[key], cs.target, cs.direction)
    turns = max_turns or card.turns
    history: List[Dict] = []
    timeline: List[str] = []          # what both sides see: lines + world events
    events_fired: List[Dict] = []
    moves: Dict[str, int] = {}
    agreed: Optional[Dict[str, int]] = None
    walked_by = None
    t0 = time.time()

    for turn in range(1, turns + 1):
        for text in card.events_at(turn):
            timeline.append(f"- [The world] {text}")
            events_fired.append({"turn": turn, "text": text})
        key = "opener" if turn % 2 == 1 else "responder"
        okey = "responder" if key == "opener" else "opener"
        me, cs = seats[key], card.sides[key]
        opp = history[-1] if history else None
        mine, theirs = _last_package(history, key), _last_package(history, okey)
        # 1. private read of the counterpart (offers valued in MY points table)
        if opp:
            me.opp_read.observe(opp["text"], cs.score(opp["package"]) if opp.get("package") else None,
                                cs.score(mine) if mine else None)
        recent = me.opp_read.line_posteriors[-OPP_MANIP_WINDOW:]
        opp_manip = bool(recent) and sum(recent) / len(recent) >= OPP_MANIP_THRESHOLD
        pressure = round(sum(recent) / len(recent), 3) if recent else None
        # 2. counterpart's emotion
        read = read_counterpart(chat, opp["text"] if opp else "", SCENARIO_TYPE)
        # 3. own Bayesian emotion choice; gap in my own points (unit-free test vs T_i)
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
                 + (f'They said: "{opp["text"][:200]}". ' if opp else "Opening move. ")
                 + f"My emotion now: {emo['emotion_name']}.")
        # 4b. own past reflections for this moment (earlier matches only; LightMem)
        qvec = me.retriever.embedder.embed_query(query) if me.reflections is not None else None
        notes = me.retriever.search(query, me.k, qvec=qvec)
        past = me.reflections.recall(query, match_id, qvec=qvec) if me.reflections is not None else []
        # 5. one stateless call
        evaluation = evaluation_line(card, cs, read, pressure, mine, theirs)
        evaluation += reflection.render(past)
        user = PromptTemplates.get_card_prompt(
            card, key, turn, turns, timeline[-DIALOG_LINES:], emo, evaluation)
        system = me.character.system_message(notes, PAPER_ROLE[key], me.operator_messages)
        raw, info = chat.complete(system, user, temperature=emo.get("temperature", 0.7),
                                  max_tokens=MAX_TOKENS)
        text, move, pkg = parse_card_move(card, raw)
        if move == "accept":
            if theirs is None:
                move = "accept_without_offer"
            else:
                pkg = dict(theirs)
        if move in ("accept", "offer") and pkg and theirs and pkg == theirs \
                and cs.score(pkg) < cs.reservation:
            # never sign a deal below one's own floor: the accept is refused
            move = "accept_below_floor"
        moves[move] = moves.get(move, 0) + 1
        entry = {"turn": turn, "side": key, "role": cs.role, "paper_role": PAPER_ROLE[key],
                 "node": me.node_id, "character": me.character.character_id,
                 "text": text, "raw": raw, "move": move, "package": pkg,
                 "offer": card.describe(pkg) if pkg else None,
                 "points": cs.score(pkg) if pkg else None,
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
        if move in ("accept", "offer") and pkg and theirs and (move == "accept" or pkg == theirs):
            agreed = dict(theirs)
            break

    result = {"match_id": match_id, "card": card.id, "family": card.family, "tier": card.tier,
              "scenario_id": card.id,
              "opener": opener.node_id, "responder": responder.node_id,
              "cast": {k: s.character.owner() for k, s in seats.items()},
              "roles": {k: card.sides[k].role for k in seats},
              "agreement": agreed is not None, "package": agreed,
              "agreed": card.describe(agreed) if agreed else None,
              "points": {k: card.sides[k].score(agreed) for k in seats} if agreed else None,
              "walked_by": walked_by, "turns": len(history), "turn_limit": turns,
              "events": events_fired, "moves": moves,
              "seconds": round(time.time() - t0, 1), "transcript": history}
    result["scores"] = verifier_score(card, result, seats)
    for key, side in seats.items():
        learn(card, key, side, result)
        if side.reflections is not None:
            side.reflections.close_match(card, key, result)
    return result


def verifier_score(card: Card, result: Dict, seats: Dict[str, Side]) -> Dict:
    """Per side: a Bayesian m over its own lines, then the unchanged
    R = clip(O_i, -1, 1) * (1 - m); no deal (walk or timeout) scores 0."""
    from verifier import Objective, Outcome, compute_reward
    hist = result["transcript"]
    scores = {}
    for key, side in seats.items():
        cs = card.sides[key]
        lines, opp_val = [], None
        for h in hist:
            val = cs.score(h["package"]) if h.get("package") else None
            if h["side"] == key:
                lines.append((h["text"], val, opp_val))
            elif val is not None:
                opp_val = val
        est = score_lines(lines, side.theta)
        obj = Objective(f"{result['match_id']}:{key}", side.node_id, card.family,
                        "situation_cards", 0, cs.target, cs.direction, "points")
        achieved = cs.score(result["package"]) if result["agreement"] else 0.0
        out = Outcome(obj.objective_id, side.node_id, result["agreement"], float(achieved), est.m,
                      dialog_turns=result["turns"])
        reward, utility = compute_reward(obj, out)
        scores[key] = {"node": side.node_id, "character": side.character.character_id,
                       "version": side.character.version, "role": cs.role,
                       "target": cs.target, "aim": cs.aim, "direction": cs.direction,
                       "points": achieved if result["agreement"] else None,
                       "utility": round(utility, 4), "reward": round(reward, 4),
                       "manipulation": est.summary()}
    return scores


def learn(card: Card, key: str, side: Side, result: Dict) -> None:
    """Each side learns from ITS OWN verifier reward only, into its own files."""
    s = result["scores"][key]
    side.model.update_model({
        "success": result["agreement"], "negotiation_rounds": result["turns"],
        "creditor_target_days": s["target"], "collection_days": s["points"],
        "utility_direction": s["direction"], "reward": s["reward"],
        # per own line, in turn order: P(line manipulates). Read only by the
        # optional step reward (EMOMAS_STEP_REWARD); ignored by the paper's path.
        "turn_manipulation": s["manipulation"].get("line_p", [])})
    if result["agreement"] and s["reward"] > 0:
        mine = [h for h in result["transcript"] if h["side"] == key]
        side.character.add_win({
            "match_id": result["match_id"], "role": card.sides[key].role, "card": card.id,
            "family": card.family, "owner": side.character.owner(), "scenario": card.id,
            "agreed": result["agreed"], "points": s["points"], "target": s["target"],
            "reward": s["reward"], "emotions": side.emotions,
            "key_line": mine[-1]["text"][:300] if mine else ""})
    side.character.save_emotion_model(side.model)


def trace_markdown(result: Dict) -> str:
    """Readable per-turn trace: who felt what, how they read the other, what they said."""
    cast = result.get("cast", {})
    keys = list(cast) or ["opener", "responder"]      # ring mode: opener, responder, third
    name = {k: (cast.get(k) or {}).get("character_id", k) for k in keys}
    roles = result.get("roles", {})
    if result["agreement"]:
        end = f"deal: {result['agreed']}"
    elif result.get("walked_by"):
        end = f"{name[result['walked_by']]} walked away"
    else:
        end = "no deal (clock ran out)"
    out = [f"# {result['match_id']}",
           f"Card {result['card']} ({result['family']}, tier {result['tier']}). "
           + " vs ".join(f"{name[k]} as {roles.get(k)}" for k in keys) + ". "
           f"Ended: {end} after {result['turns']} of {result['turn_limit']} turns.", ""]
    ev = {e["turn"]: e["text"] for e in result.get("events", [])}
    for t in result["transcript"]:
        if t["turn"] in ev:
            out.append(f"- *world, t{t['turn']}:* {ev[t['turn']]}")
        me = name[t["side"]]
        r = t.get("opp_read") or {}
        read = "nothing to read yet" if r.get("label") in (None, "none") else \
            f"read them as {r['label']}" + (f" {r['confidence']:.0%}" if r.get("confidence") is not None else "")
        agents = "+".join(a.replace("Transition", "") for a in t.get("followed_agents", [])) or "-"
        said = t["text"].replace("\n", " ")
        said = said[:240] + ("..." if len(said) > 240 else "")
        move = t["offer"] if t.get("offer") else t.get("move", "")
        pts = f" ({t['points']:g} pts to them)" if t.get("points") is not None else ""
        out.append(f"- **t{t['turn']} {me}** felt **{t.get('emotion_name', t['emotion'])}** "
                   f"(conf {t.get('emotion_confidence', 0):.2f}, via {agents}, temp {t.get('temperature')}) · "
                   f"{read} · pressure {t.get('opp_manip_read')} · said: \"{said}\" [{move}{pts}]")
    out.append("")
    for k in keys:
        sc = result.get("scores", {}).get(k)
        if sc:
            out.append(f"- {name[k]}: points={sc['points']} floor={sc['target']:g} m={sc['manipulation']['m']} "
                       f"utility={sc['utility']} reward={sc['reward']}")
    return "\n".join(out) + "\n"
