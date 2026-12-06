"""
A character, and the slot it sits in.

Slots are the pods: node_a, node_b, node_c (NODE_ID). Isolation, networks and
keys belong to the slot. Characters are swappable definitions in the library:

  characters/<character_id>/character.md   standardized prompt (front matter + persona)
  characters/<character_id>/notes/*.md     its RAG notes
  slots.yaml                               which character sits in which slot

State is held per character AND per slot, so it never crosses pods:

  mem_banks/<slot>/<character_id>/state.json         owner: slot, character_id, version
  mem_banks/<slot>/<character_id>/rag/               its RAG index
  mem_banks/<slot>/<character_id>/emotion_model.json its Bayesian orchestrator + Q-table
  mem_banks/<slot>/<character_id>/wins.jsonl         its wins

Swapping a character out leaves its state on disk; swapping it back into the
same slot resumes it. The same character in another slot starts fresh. Any
state whose owner (slot, character_id, version) differs is refused.

In a pod (compose): NODE_ID=node_x, CHARACTER_ID, CHARACTER_DIR=/character
(that character's folder, read-only), MEM_BANK=/mem_bank (that slot's folder
for that character only).
"""

import json
import os
import re
import textwrap
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

SLOTS = ("node_a", "node_b", "node_c")
NODES = SLOTS                                   # back-compat name
EMOTIONS7 = ("happy", "surprising", "angry", "sad", "disgust", "fear", "neutral")
STATUSES = ("stable", "experimental", "example")
ROLES = ("creditor", "debtor")
_ID = re.compile(r"^[a-z][a-z0-9_]{1,40}$")

# Front matter schema: field -> (type, required, help)
SCHEMA = {
    "id":                 (str,  True,  "lowercase id, same as the folder name"),
    "display_name":       (str,  True,  "shown in the prompt heading"),
    "version":            (str,  True,  'quoted string, e.g. "1.0"; bump it to start fresh state'),
    "status":             (str,  True,  f"one of {STATUSES}"),
    "disposition":        (str,  True,  "short posture summary"),
    "risk_tolerance":     (str,  True,  "e.g. low / moderate / adaptive"),
    "emotional_register": (str,  True,  "e.g. steady / warm and curious"),
    "opening_style":      (str,  True,  "one sentence, rendered into the prompt"),
    "concession_style":   (str,  True,  "one sentence, rendered into the prompt"),
    "hard_rules":         (list, True,  "this character's own rules (strings); shared rules are added"),
    "preferred_emotions": (list, False, f"subset of {EMOTIONS7}; recorded, not yet used by the model"),
    "avoided_emotions":   (list, False, f"subset of {EMOTIONS7}; recorded, not yet used by the model"),
    "role_overrides":     (dict, False, "{creditor: '...', debtor: '...'}: extra guidance when in that role"),
}

# Rules every character gets, rendered per slot. A character file may not
# replace them (it may not contain a '## Hard rules' section).
SHARED_RULES = (
    "Optimize for a durable agreement, **minimizing manipulation** of the "
    "counterparty (this is an explicit EmoMAS design goal — never invert it).",
    "Reason only over your own pod's state. You cannot see nodes {others}.",
    "You never emit raw text onto the ring — only the vector your encoders "
    "produce. Anything you want peers to \"know\" must survive as geometry.",
)


class OwnershipError(PermissionError):
    """A path or state file belongs to a different slot, character or version."""


class CharacterSpecError(ValueError):
    """A character.md does not follow the standard template."""


# ------------------------------------------------------------------ spec
def _split_front_matter(text: str, path: str):
    if not text.startswith("---"):
        raise CharacterSpecError(f"{path}: must start with a '---' YAML front matter block")
    parts = text[3:].split("\n---", 1)
    if len(parts) < 2:
        raise CharacterSpecError(f"{path}: front matter is not closed with '---'")
    fm, rest = parts
    body = rest.split("\n", 1)[1] if "\n" in rest else ""
    return fm, body


def parse_spec(text: str, path: str = "character.md", folder_id: Optional[str] = None) -> Dict[str, Any]:
    """Parse and validate a standardized character file. Raises CharacterSpecError
    listing every problem found."""
    import yaml
    fm, body = _split_front_matter(text, path)
    try:
        meta = yaml.safe_load(fm) or {}
    except yaml.YAMLError as e:
        raise CharacterSpecError(f"{path}: front matter is not valid YAML: {e}") from e
    if not isinstance(meta, dict):
        raise CharacterSpecError(f"{path}: front matter must be a mapping")
    errs = []
    for k in meta:
        if k not in SCHEMA:
            errs.append(f"unknown field {k!r} (allowed: {', '.join(SCHEMA)})")
    for k, (typ, req, hint) in SCHEMA.items():
        if k not in meta:
            if req:
                errs.append(f"missing required field {k!r} ({hint})")
            continue
        v = meta[k]
        if not isinstance(v, typ) or (typ is str and not v.strip()):
            errs.append(f"field {k!r} must be a non-empty {typ.__name__} ({hint}); got {v!r}")
    if not errs:
        if not _ID.match(meta["id"]):
            errs.append(f"id {meta['id']!r} must match {_ID.pattern}")
        if folder_id and meta["id"] != folder_id:
            errs.append(f"id {meta['id']!r} does not match its folder {folder_id!r}")
        if meta["status"] not in STATUSES:
            errs.append(f"status {meta['status']!r} not in {STATUSES}")
        if not meta["hard_rules"] or not all(isinstance(r, str) and r.strip() for r in meta["hard_rules"]):
            errs.append("hard_rules must be a non-empty list of strings")
        for k in ("preferred_emotions", "avoided_emotions"):
            bad = [e for e in meta.get(k, []) if e not in EMOTIONS7]
            if bad:
                errs.append(f"{k} has unknown emotions {bad}; use {EMOTIONS7}")
        for r, v in (meta.get("role_overrides") or {}).items():
            if r not in ROLES or not isinstance(v, str):
                errs.append(f"role_overrides: {r!r} must be one of {ROLES} with a string value")
    if not body.strip():
        errs.append("persona body (below the front matter) is empty")
    if re.search(r"^##\s+Hard rules", body, re.M | re.I):
        errs.append("the body may not contain '## Hard rules'; put this character's rules in "
                    "hard_rules (the shared rules are added automatically)")
    if re.search(r"^#\s", body, re.M):
        errs.append("the body may not contain a '# ' title; the heading is rendered from display_name")
    if errs:
        raise CharacterSpecError(f"{path}:\n  - " + "\n  - ".join(errs))
    meta["body"] = body.strip()
    return meta


def _bullet(text: str) -> str:
    return textwrap.fill(text, width=79, initial_indent="- ", subsequent_indent="  ",
                         break_on_hyphens=False)


def render_prompt(spec: Dict[str, Any], slot: str) -> str:
    letter = slot[-1].upper()
    others = " or ".join(s[-1].upper() for s in SLOTS if s != slot)
    rules = [r.format(others=others) for r in SHARED_RULES] + list(spec["hard_rules"])
    name = spec["display_name"].strip().strip('"')
    return (f"# Character: Node {letter} — \"{name}\"\n\n"
            f"{spec['body']}\n\n"
            f"## Style\n{_bullet('**Opening:** ' + spec['opening_style'])}\n"
            f"{_bullet('**Concessions:** ' + spec['concession_style'])}\n\n"
            "## Hard rules\n" + "\n".join(_bullet(r) for r in rules))


# ------------------------------------------------------------------ slots
def read_slots(root: str) -> Dict[str, str]:
    import yaml
    path = os.path.join(root, "slots.yaml")
    with open(path, "r", encoding="utf-8") as fh:
        m = yaml.safe_load(fh) or {}
    if set(m) != set(SLOTS) or not all(isinstance(v, str) for v in m.values()):
        raise CharacterSpecError(f"{path}: must map exactly {SLOTS} to character ids; got {m}")
    return dict(m)


def library_ids(root: str) -> List[str]:
    d = os.path.join(root, "characters")
    return sorted(x for x in os.listdir(d)
                  if not x.startswith("_") and os.path.isfile(os.path.join(d, x, "character.md")))


# ------------------------------------------------------------------ character
@dataclass
class Character:
    node_id: str                 # the slot (NODE_ID)
    character_dir: str           # characters/<id>/ (read-only)
    mem_bank: str                # mem_banks/<slot>/<id>/
    spec: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, slot: str, character_dir: str, mem_bank: str) -> "Character":
        if slot not in SLOTS:
            raise ValueError(f"unknown slot {slot!r}; slots are {SLOTS}")
        path = os.path.join(character_dir, "character.md")
        with open(path, "r", encoding="utf-8") as fh:
            spec = parse_spec(fh.read(), path, os.path.basename(os.path.normpath(character_dir)))
        ch = cls(slot, character_dir, mem_bank, spec)
        ch._claim_state()
        return ch

    @classmethod
    def from_env(cls) -> "Character":
        """Pod: the folder name of /character is not the id, so no folder check there;
        CHARACTER_ID (from slots.yaml via apply_slots.py) is checked instead."""
        cdir = os.environ.get("CHARACTER_DIR", "/character")
        with open(os.path.join(cdir, "character.md"), "r", encoding="utf-8") as fh:
            spec = parse_spec(fh.read(), os.path.join(cdir, "character.md"))
        want = os.environ.get("CHARACTER_ID")
        if want and want != spec["id"]:
            raise OwnershipError(f"CHARACTER_ID={want!r} but {cdir} holds {spec['id']!r}")
        slot = os.environ["NODE_ID"]
        if slot not in SLOTS:
            raise ValueError(f"unknown slot {slot!r}")
        ch = cls(slot, cdir, os.environ.get("MEM_BANK", "/mem_bank"), spec)
        ch._claim_state()
        return ch

    @classmethod
    def for_slot(cls, slot: str, root: str, character_id: Optional[str] = None) -> "Character":
        """Host: the character slots.yaml puts in this slot (or the given override)."""
        if slot not in SLOTS:
            raise ValueError(f"unknown slot {slot!r}; slots are {SLOTS}")
        cid =character_id or read_slots(root)[slot]
        cdir = os.path.join(root, "characters", cid)
        if not os.path.isfile(os.path.join(cdir, "character.md")):
            raise CharacterSpecError(f"no character {cid!r} in {os.path.join(root, 'characters')} "
                                     f"(have: {', '.join(library_ids(root))})")
        return cls.load(slot, cdir, os.path.join(root, "mem_banks", slot, cid))

    for_node = for_slot                                   # back-compat name

    # ---- identity ----
    @property
    def character_id(self) -> str:
        return self.spec["id"]

    @property
    def version(self) -> str:
        return self.spec["version"]

    @property
    def skills_dir(self) -> str:
        return os.path.join(self.character_dir, "notes")

    def owner(self) -> Dict[str, str]:
        return {"slot": self.node_id, "character_id": self.character_id, "version": self.version}

    def check_owner(self, found: Optional[Dict[str, Any]], what: str) -> None:
        if found != self.owner():
            raise OwnershipError(f"{what} belongs to {found}, not {self.owner()}; refusing to load it. "
                                 f"(A new version starts fresh: move the old state folder aside, "
                                 f"or keep the old version.)")

    def _claim_state(self) -> None:
        p = os.path.join(self.mem_bank, "state.json")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as fh:
                self.check_owner(json.load(fh).get("owner"), p)
            return
        os.makedirs(self.mem_bank, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump({"owner": self.owner(), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, fh, indent=1)

    # ---- prompt ----
    @property
    def prompt(self) -> str:
        return render_prompt(self.spec, self.node_id)

    def system_message(self, notes: List[Any], role: Optional[str] = None,
                       operator_messages: Optional[List[str]] = None) -> str:
        """Character prompt (+ its role override), the notes retrieved for this turn,
        and any operator messages delivered for this cycle (character/inbox.py)."""
        from .inbox import render_for_prompt
        msg = self.prompt
        extra = (self.spec.get("role_overrides") or {}).get(role or "")
        if extra:
            msg += f"\n\n## When you are the {role}\n{extra.strip()}"
        if notes:
            lines = "\n".join(f"- ({n.title}) {n.text}" for n in notes)
            msg += ("\n\n## Your own notes for this moment (retrieved; use them only if they fit)\n"
                    + lines)
        return msg + render_for_prompt(operator_messages or [])

    # ---- private files ----
    def path(self, *parts: str) -> str:
        p = os.path.join(self.mem_bank, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def add_win(self, win: Dict[str, Any]) -> None:
        with open(self.path("wins.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(win, ensure_ascii=False) + "\n")

    def wins(self) -> List[Dict[str, Any]]:
        p = os.path.join(self.mem_bank, "wins.jsonl")
        if not os.path.exists(p):
            return []
        with open(p, "r", encoding="utf-8") as fh:
            return [json.loads(l) for l in fh if l.strip()]

    # ---- learned emotion model (own state, own file) ----
    def save_emotion_model(self, model) -> None:
        orch, rl = model.orchestrator, model.online_rl_agent
        state = {
            "owner": self.owner(),
            "reliability": {f"{a}|{c}": v.tolist() for (a, c), v in orch.agent_reliability.items()},
            "success": {k: v.tolist() for k, v in orch.context_success_counts.items()},
            "failure": {k: v.tolist() for k, v in orch.context_failure_counts.items()},
            "q": {k: v.tolist() for k, v in rl.table.q.items()},
            "visits": dict(rl.table.visits),
            # learning upgrades in force (q_state.LearningConfig); Q_B only with double Q
            "learning": rl.learning.to_dict(),
            "recent_successes": [bool(x) for x in model.recent_successes],
        }
        if rl.table.double:
            state["q_b"] = {k: v.tolist() for k, v in rl.table.q_b.items()}
        # Q-tables of the other gap bucketing (2 vs 4 tiers), parked by load so a
        # switch of EMOMAS_GAP_TIERS never throws learning away.
        parked = dict(getattr(model, "_parked_q", None) or {})
        parked.pop(str(rl.learning.gap_tiers), None)
        if parked:
            state["parked_q"] = parked
        # Calibrated scorer + CPU coherence student (EMOMAS_CALIBRATED_SCORING).
        # When the switch is off this run, the saved state is carried unchanged.
        scorer = getattr(model, "scorer", None)
        calib = scorer.state_dict() if scorer is not None else getattr(model, "_carried_calibration", None)
        if calib:
            state["calibration"] = calib
        # Write to a temp file and swap it in, so a crash mid-write never leaves a
        # truncated emotion_model.json behind (runs are meant to go on for a long time).
        p = self.path("emotion_model.json")
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh)
        os.replace(tmp, p)

    def load_emotion_model(self, model) -> bool:
        p = os.path.join(self.mem_bank, "emotion_model.json")
        if not os.path.exists(p):
            return False
        with open(p, "r", encoding="utf-8") as fh:
            state = json.load(fh)
        self.check_owner(state.get("owner"), p)
        orch, rl = model.orchestrator, model.online_rl_agent
        for k, v in state["reliability"].items():
            a, c = k.split("|", 1)
            orch.agent_reliability[(a, c)] = np.asarray(v, dtype=float)
        for k, v in state["success"].items():
            orch.context_success_counts[k] = np.asarray(v, dtype=float)
        for k, v in state["failure"].items():
            orch.context_failure_counts[k] = np.asarray(v, dtype=float)
        # Q-tables are kept per gap bucketing (2 vs 4 tiers): their keys never mix.
        # The one in use is "q"/"q_b"/"visits"; any other sits in "parked_q" and
        # resumes when that bucketing is switched back on.
        saved_tiers = int((state.get("learning") or {}).get("gap_tiers", 2))
        tiers = rl.learning.gap_tiers
        parked = dict(state.get("parked_q") or {})
        if saved_tiers != tiers:
            parked[str(saved_tiers)] = {"q": state["q"], "q_b": state.get("q_b") or {},
                                        "visits": state["visits"]}
        tables = ({"q": state["q"], "q_b": state.get("q_b") or {}, "visits": state["visits"]}
                  if saved_tiers == tiers else parked.pop(str(tiers), None))
        if tables is not None:
            for k, v in tables["q"].items():
                rl.table.q[k] = np.asarray(v, dtype=float)
            # Q_B: as saved, or (double Q newly switched on) copied from Q_A on first use
            for k, v in (tables.get("q_b") or {}).items():
                rl.table.q_b[k] = np.asarray(v, dtype=float)
            rl.table.visits.update({k: int(v) for k, v in tables["visits"].items()})
        else:
            print(f"  note: {p} has no {tiers}-tier gap Q-table yet, so it starts fresh; "
                  f"the {saved_tiers}-tier one is kept for when you switch back")
        model._parked_q = parked
        calib = state.get("calibration")
        scorer = getattr(model, "scorer", None)
        if calib and scorer is not None:
            scorer.load_state_dict(calib)
        model._carried_calibration = calib
        model.recent_successes = list(state.get("recent_successes", []))
        return True
