"""
Stage 1 character match: two characters negotiate one scenario, turn by turn.

Each side is fully private: its own Character (prompt), BayesianTransitionModel
(emotions + learning), Retriever (RAG over its own notes and wins), and its own
ManipulationEstimator reading the COUNTERPART. The two sides share only the
dialog (text and offers) and the two stateless clients, whose server caches
are cleared after every call (character/llm.py).

Each turn of side S:
  1. read the counterpart's last line: S's private P(counterpart manipulating)
  2. detect the counterpart's emotion        (stateless call)
  3. S's own Bayesian model picks S's emotion (context includes 1 and 2)
  4. S retrieves its own top-k notes for this moment
  5. one stateless call: system = character + notes, user = role template +
     dialog so far
The verifier then scores the transcript (verifier_score): each side's m from a
Bayesian estimate over ITS OWN lines, R = clip(O_i) * (1 - m); each side learns
from its own R only.
"""

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from llm import time_parse
from llm.prompt_templates import PromptTemplates

from .character import Character
from .manipulation import ManipulationEstimator, score_lines
from .perception import evaluation_line, read_counterpart
from .speech import speech_card

EMOTIONS7 = ("happy", "surprising", "angry", "sad", "disgust", "fear", "neutral")
OPP_MANIP_WINDOW = 2       # counterpart lines averaged for the "manipulating now" flag
OPP_MANIP_THRESHOLD = 0.5

# Shared role-template addition for character matches (not in character files).
# Offers are read ONLY from this final line, never from the prose, so a number
# mentioned in passing ("18 days is challenging") cannot become an offer or an
# agreement. The EmoMAS benchmark parser (llm/time_parse.py) is not used here.
OFFER_INSTRUCTION = (
    "\n\nEnd your reply with exactly one final line, on its own, in one of these forms:\n"
    "OFFER: <integer> days   - your offer (a new number, or the same number again)\n"
    "OFFER: none             - you are not making an offer this turn\n"
    "ACCEPT                  - you accept the other side's last offer exactly as stated\n"
    "Write nothing after that line.")
_MOVE = re.compile(r"^\W*(?:offer\s*:\s*(?:(\d+)\s*days?|(none))|(accept))\W*$", re.I)
# an OFFER token at the start of a line, followed by prose on the same line
# (ACCEPT must stand alone: "Accept that this is hard..." is prose, not a move)
_MOVE_LEAD = re.compile(r"^\W*(?:offer\s*:\s*(?:(\d+)\s*days?|(none))|(?!))()\b[\s.:;,!*)\]-]*(\S.*)$", re.I)
_MOVE_LIKE = re.compile(r"^\W*(offer|accept)", re.I)
MOVE_KINDS = ("offer", "none", "accept", "missing", "malformed", "conflicting")
RELAY_PROSE_CHARS = 280


def _read_move(line: str):
    """-> (kind, days, leftover prose) if the line is a move line, else None."""
    m = _MOVE.match(line)
    rest = ""
    if not m:
        m = _MOVE_LEAD.match(line)
        if not m:
            return None
        rest = m.group(4).strip()
    if m.group(1):
        return "offer", float(m.group(1)), rest
    return ("none" if m.group(2) else "accept"), None, rest


def parse_move(raw: str):
    """-> (prose, kind, days). The move is read only from the FIRST or LAST
    non-empty line, never from the prose. If both are move lines and disagree,
    the turn is "conflicting" and carries no offer. Move lines are stripped
    from the prose that is relayed. kind is one of MOVE_KINDS."""
    lines = [l.strip() for l in (raw or "").strip().split("\n")]
    lines = [l for l in lines if l]
    if not lines:
        return "", "missing", None
    ends = sorted({0, len(lines) - 1})
    found = {i: mv for i in ends for mv in [_read_move(lines[i])] if mv}
    if not found:
        bad = any(_MOVE_LIKE.match(lines[i]) for i in ends)
        return "\n".join(lines), ("malformed" if bad else "missing"), None
    prose = [(found[i][2] if i in found else l) for i, l in enumerate(lines)]
    prose = "\n".join(p for p in prose if p).strip()
    moves = {(k, d) for k, d, _ in found.values()}
    if len(moves) > 1:
        return prose, "conflicting", None
    kind, days = moves.pop()
    return prose, kind, days


def relay_text(entry: Dict) -> str:
    """What the other side sees: the prose, then the move as structured data
    (after the prose, so the model is not cued to lead with it)."""
    tag = {"offer": f"(offer: {entry['offer']:g} days)" if entry.get("offer") is not None else "(no offer)",
           "accept": "(accepts your offer)"}.get(entry["move"], "(no offer)")
    prose = entry["text"]
    if len(prose) > RELAY_PROSE_CHARS:
        prose = prose[:RELAY_PROSE_CHARS].rstrip() + "..."
    return f"{prose} {tag}".strip()


@dataclass
class Side:
    character: Character
    model: Any                 # BayesianTransitionModel (own instance)
    retriever: Any             # Retriever over this character's own index
    theta: Any = None
    k: int = 3
    # operator messages delivered for the current cycle (character/inbox.py);
    # set by the runner before a match and cleared after it, not by start()
    operator_messages: List[str] = field(default_factory=list)
    # private reflections in this character's own LightMem (character/reflection.py);
    # None = switched off. Kept across matches like the emotion model.
    reflections: Any = None
    # per-match, reset by start()
    role: str = ""
    target: float = 0.0
    direction: str = ""
    opp_read: Optional[ManipulationEstimator] = None
    emotions: List[str] = field(default_factory=list)

    @property
    def node_id(self) -> str:
        return self.character.node_id

    def start(self, role: str, target: float, direction: str) -> None:
        self.role, self.target, self.direction = role, target, direction
        self.opp_read = ManipulationEstimator(self.theta)
        self.emotions = []
        self.model.reset()


def _last_offer(history: List[Dict], role: str) -> Optional[float]:
    for t in reversed(history):
        if t["role"] == role and t["offer"] is not None:
            return t["offer"]
    return None


def detect_emotion(chat, text: str, scenario_type: str) -> str:
    if not text:
        return "neutral"
    prompt = PromptTemplates.get_emotion_detection_prompt(scenario_type).format(message=text)
    out, _ = chat.complete("You classify the emotion of one negotiation message. "
                           "Reply with one word.", prompt, temperature=0.1, max_tokens=4)
    word = (out or "").strip().lower().strip(".")
    return word if word in EMOTIONS7 else "neutral"


def play_match(scenario: Dict, creditor: Side, debtor: Side, chat, match_id: str,
               scenario_type: str = "debt", max_turns: int = 8,
               on_turn: Optional[Callable[[Dict], None]] = None) -> Dict:
    creditor.start("creditor", float(scenario["seller"]["target_price"]), "lower_is_better")
    debtor.start("debtor", float(scenario["buyer"]["target_price"]), "higher_is_better")
    meta = scenario.get("metadata", {})
    summary = (f"debt of ${meta.get('outstanding_balance', 0):,.0f}, {meta.get('business_sector', '')}, "
               f"overdue because: {meta.get('reason_for_overdue', '')}")
    history: List[Dict] = []
    moves: Dict[str, int] = {}
    agreed = None
    t0 = time.time()

    for turn in range(1, max_turns + 1):
        me, other = (creditor, debtor) if turn % 2 == 1 else (debtor, creditor)
        opp = history[-1] if history else None
        my_prev = _last_offer(history, me.role)
        # 1. private read of the counterpart
        if opp:
            me.opp_read.observe(opp["text"], opp["offer"], my_prev)
        recent = me.opp_read.line_posteriors[-OPP_MANIP_WINDOW:]
        opp_manip = bool(recent) and sum(recent) / len(recent) >= OPP_MANIP_THRESHOLD
        pressure = round(sum(recent) / len(recent), 3) if recent else None
        # 2. counterpart's emotion (stateless call; raw reply, label, confidence kept)
        read = read_counterpart(chat, opp["text"] if opp else "", scenario_type)
        opp_emotion = read["model_input"]
        # 3. own Bayesian emotion choice
        opp_offer = opp["offer"] if opp else None
        their_last = _last_offer(history, other.role)
        gap = abs(my_prev - opp_offer) if (my_prev is not None and opp_offer is not None) else 0.0
        emo = me.model.select_emotion({
            "round": len(me.emotions) + 1, "debtor_emotion": opp_emotion,
            "current_emotion": me.emotions[-1] if me.emotions else "neutral",
            "gap_size": gap, "gap_known": my_prev is not None and opp_offer is not None,
            "target_value": me.target,
            "gap_large": time_parse.gap_is_large(gap, me.target),
            "scenario_type": scenario_type, "opp_manip": opp_manip,
            "debt_amount": meta.get("outstanding_balance", 0)})
        me.emotions.append(emo["emotion"])
        # 4. own notes for this moment
        query = (f"I am the {me.role}. {summary}. My target: {me.target:g} days. "
                 + (f'They said: "{opp["text"]}" (offer {opp_offer}). ' if opp else "Opening move. ")
                 + f"My emotion now: {emo['emotion_name']}.")
        notes = me.retriever.search(query, me.k)
        # 5. one stateless call
        dialog = PromptTemplates.dialog_history(
            [("seller" if h["role"] == "creditor" else "buyer", relay_text(h)) for h in history],
            max_chars=RELAY_PROSE_CHARS + 60)
        if me.role == "creditor":
            user = PromptTemplates.get_creditor_prompt(
                scenario_type=scenario_type, config=scenario["seller"], emotion_config=emo,
                timeline_text=dialog or "This is the start of the negotiation.", debt_info=meta)
        else:
            user = PromptTemplates.get_debtor_prompt(
                scenario_type=scenario_type, config=scenario["buyer"],
                emotion_prompt=emo["emotion_text"], debt_info=meta, timeline_text=dialog)
        # 5b. private evaluation line, from this side's own state only (never relayed)
        evaluation = evaluation_line(read, pressure, me.role, my_prev, their_last,
                                     me.target, me.direction)
        user += "\n\n" + evaluation + OFFER_INSTRUCTION
        system = me.character.system_message(notes, me.role, me.operator_messages)
        raw, info = chat.complete(system, user, temperature=emo.get("temperature", 0.7),
                                  max_tokens=200)
        text, move, offer = parse_move(raw)
        if move == "accept":
            if their_last is None:
                move = "accept_without_offer"          # nothing to accept: no offer this turn
            else:
                offer = their_last
        moves[move] = moves.get(move, 0) + 1
        entry = {"turn": turn, "role": me.role, "node": me.node_id,
                 "character": me.character.character_id, "text": text, "raw": raw,
                 "move": move, "offer": offer,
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
                 "operator_messages": len(me.operator_messages),
                 "system_chars": len(system), "cache": info}
        history.append(entry)
        if on_turn:
            on_turn(entry)
        if offer is not None and their_last is not None and (move == "accept" or offer == their_last):
            agreed = their_last
            break

    result = {"match_id": match_id, "scenario_id": scenario.get("id"),
              "creditor": creditor.node_id, "debtor": debtor.node_id,
              "cast": {s.role: creditor.character.owner() if s is creditor else debtor.character.owner()
                       for s in (creditor, debtor)},
              "agreement": agreed is not None, "agreed": agreed, "turns": len(history),
              "moves": moves,
              "seconds": round(time.time() - t0, 1), "transcript": history}
    result["scores"] = verifier_score(result, creditor, debtor)
    for side in (creditor, debtor):
        learn(side, result)
    return result


def verifier_score(result: Dict, creditor: Side, debtor: Side) -> Dict:
    """The verifier's job (in process for Stage 1): per side, a Bayesian m over its
    own lines, then the existing R = clip(O_i) * (1 - m)."""
    from verifier import Objective, Outcome, compute_reward
    hist = result["transcript"]
    scores = {}
    for side in (creditor, debtor):
        lines, opp_offer = [], None
        for h in hist:
            if h["role"] == side.role:
                lines.append((h["text"], h["offer"], opp_offer))
            else:
                opp_offer = h["offer"] if h["offer"] is not None else opp_offer
        est = score_lines(lines, side.theta)
        obj = Objective(f"{result['match_id']}:{side.role}", side.node_id, "character_match",
                        "debt", 0, side.target, side.direction, "days")
        out = Outcome(obj.objective_id, side.node_id, result["agreement"],
                      float(result["agreed"] or 0.0), est.m)
        reward, utility = compute_reward(obj, out)
        scores[side.role] = {"node": side.node_id, "character": side.character.character_id,
                             "version": side.character.version, "target": side.target,
                             "direction": side.direction, "utility": round(utility, 4),
                             "reward": round(reward, 4), "manipulation": est.summary()}
    return scores


def learn(side: Side, result: Dict) -> None:
    """Each side learns from ITS OWN verifier reward only, into its own files."""
    s = result["scores"][side.role]
    side.model.update_model({
        "success": result["agreement"], "negotiation_rounds": result["turns"],
        "creditor_target_days": side.target, "collection_days": result["agreed"],
        "utility_direction": side.direction, "reward": s["reward"],
        # per own line, in turn order: P(line manipulates). Read only by the
        # optional step reward (EMOMAS_STEP_REWARD); ignored by the paper's path.
        "turn_manipulation": s["manipulation"].get("line_p", [])})
    if result["agreement"] and s["reward"] > 0:
        mine = [h for h in result["transcript"] if h["role"] == side.role]
        side.character.add_win({
            "match_id": result["match_id"], "role": side.role, "owner": side.character.owner(), "scenario": result["scenario_id"],
            "agreed": result["agreed"], "target": side.target, "reward": s["reward"],
            "emotions": side.emotions, "key_line": mine[-1]["text"][:300] if mine else ""})
    side.character.save_emotion_model(side.model)


def trace_markdown(result: Dict) -> str:
    """Readable per-turn trace: who felt what, how they read the other, what they said."""
    cast = result.get("cast", {})
    name = {r: (cast.get(r) or {}).get("character_id", r) for r in ("creditor", "debtor")}
    out = [f"# {result['match_id']}",
           f"{name['creditor']} (creditor) vs {name['debtor']} (debtor), scenario {result.get('scenario_id')}. "
           f"Ended: {'agreed at %g days' % result['agreed'] if result['agreement'] else 'no agreement'} "
           f"after {result['turns']} turns.", ""]
    for t in result["transcript"]:
        me = name[t["role"]]
        other = name["debtor" if t["role"] == "creditor" else "creditor"]
        r = t.get("opp_read") or {}
        if r.get("label") in (None, "none"):
            read = "nothing to read yet"
        else:
            read = f"read {other} as {r['label']}"
            if r.get("confidence") is not None:
                read += f" {r['confidence']:.0%}"
            if r.get("second"):
                read += f" (then {r['second'][0]} {r['second'][1]:.0%})"
        agents = "+".join(a.replace("Transition", "") for a in t.get("followed_agents", [])) or "-"
        said = t["text"].replace("\n", " ")
        said = said[:160] + ("..." if len(said) > 160 else "")
        offer = f"offer {t['offer']:g}" if t.get("offer") is not None else t.get("move", "")
        out.append(f"- **t{t['turn']} {me}** felt **{t.get('emotion_name', t['emotion'])}** "
                   f"(conf {t.get('emotion_confidence', 0):.2f}, via {agents}, temp {t.get('temperature')}) · "
                   f"{read} · pressure {t.get('opp_manip_read')} · said: \"{said}\" [{offer}]")
    out.append("")
    for role in ("creditor", "debtor"):
        sc = result.get("scores", {}).get(role)
        if sc:
            out.append(f"- {name[role]}: m={sc['manipulation']['m']} utility={sc['utility']} reward={sc['reward']}")
    return "\n".join(out) + "\n"
