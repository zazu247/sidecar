"""
A character: one pod's identity, prompt, notes and private state.

In a pod (compose):  NODE_ID, CHARACTER_PROMPT=/prompts/node_x.md,
                     SKILLS_DIR=/skills, MEM_BANK=/mem_bank
On the host:         Character.for_node("node_a", root) ->
                     prompts/node_a.md, skills/node_a/, mem_banks/node_a/

Each host path must name the character's own node id, so a character can never
be pointed at another node's notes or memory by mistake. Everything a character
writes (RAG index, learned emotion model, wins) goes under its own mem_bank.
"""

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

NODES = ("node_a", "node_b", "node_c")


class OwnershipError(PermissionError):
    """A path or file belongs to a different character."""


@dataclass
class Character:
    node_id: str
    prompt_path: str
    skills_dir: str
    mem_bank: str

    @classmethod
    def from_env(cls) -> "Character":
        return cls(os.environ["NODE_ID"], os.environ["CHARACTER_PROMPT"],
                   os.environ.get("SKILLS_DIR", "/skills"), os.environ.get("MEM_BANK", "/mem_bank"))

    @classmethod
    def for_node(cls, node_id: str, root: str) -> "Character":
        if node_id not in NODES:
            raise ValueError(f"unknown node {node_id!r}")
        c = cls(node_id, os.path.join(root, "prompts", f"{node_id}.md"),
                os.path.join(root, "skills", node_id), os.path.join(root, "mem_banks", node_id))
        for p in (c.skills_dir, c.mem_bank):
            if os.path.basename(os.path.normpath(p)) != node_id:
                raise OwnershipError(f"{p} is not {node_id}'s")
        return c

    # ---- prompt ----
    @property
    def prompt(self) -> str:
        with open(self.prompt_path, "r", encoding="utf-8") as fh:
            return fh.read().strip()

    def system_message(self, notes: List[Any]) -> str:
        """Character prompt plus the notes retrieved for this turn."""
        msg = self.prompt
        if notes:
            lines = "\n".join(f"- ({n.title}) {n.text}" for n in notes)
            msg += ("\n\n## Your own notes for this moment (retrieved; use them only if they fit)\n"
                    + lines)
        return msg

    # ---- private files ----
    def path(self, *parts: str) -> str:
        p = os.path.join(self.mem_bank, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def add_win(self, win: Dict[str, Any]) -> None:
        """Own wins log; the retriever indexes it next to the skills notes."""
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
            "node_id": self.node_id,
            "reliability": {f"{a}|{c}": v.tolist() for (a, c), v in orch.agent_reliability.items()},
            "success": {k: v.tolist() for k, v in orch.context_success_counts.items()},
            "failure": {k: v.tolist() for k, v in orch.context_failure_counts.items()},
            "q": {k: v.tolist() for k, v in rl.table.q.items()},
            "visits": dict(rl.table.visits),
            "recent_successes": [bool(x) for x in model.recent_successes],
        }
        with open(self.path("emotion_model.json"), "w", encoding="utf-8") as fh:
            json.dump(state, fh)

    def load_emotion_model(self, model) -> bool:
        p = os.path.join(self.mem_bank, "emotion_model.json")
        if not os.path.exists(p):
            return False
        with open(p, "r", encoding="utf-8") as fh:
            state = json.load(fh)
        if state.get("node_id") != self.node_id:
            raise OwnershipError(f"{p} belongs to {state.get('node_id')!r}, not {self.node_id!r}")
        orch, rl = model.orchestrator, model.online_rl_agent
        for k, v in state["reliability"].items():
            a, c = k.split("|", 1)
            orch.agent_reliability[(a, c)] = np.asarray(v, dtype=float)
        for k, v in state["success"].items():
            orch.context_success_counts[k] = np.asarray(v, dtype=float)
        for k, v in state["failure"].items():
            orch.context_failure_counts[k] = np.asarray(v, dtype=float)
        for k, v in state["q"].items():
            rl.table.q[k] = np.asarray(v, dtype=float)
        rl.table.visits.update({k: int(v) for k, v in state["visits"].items()})
        model.recent_successes = list(state.get("recent_successes", []))
        return True
