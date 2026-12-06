"""
The task orchestrator: one task in, three emowrap characters working on it,
one merged answer out, and a measured effect per character that it learns from.

For one task:

1. Deliver operator messages: each character's unread messages (inbox.py) are
   delivered at the start of this cycle; the character replies once.
2. Split: the planner splits the task into three parts, each with a category
   and a per-character fit (planner.py).
3. Assign: each character gets one part, by fit plus a Thompson sample of its
   learned emowrap effect in that category (planner.assign, effects.py).
4. Work, twice per part: the same agent (same model, same user message) answers
   once WITH the emowrap (the character's prompt, its retrieved notes and its
   operator messages as the system message) and once WITHOUT it (a neutral
   system message). Each character sees only the task and its own part.
5. Judge: a blind judge scores both answers in both orders (judge.py).
6. Learn: effect = (with - without) / 10 is appended to the character's own
   ledger (mem_banks/<slot>/<character>/orchestrator_effects.jsonl), which moves
   the posterior the next assignment samples from.
7. Merge: a neutral call merges the three emowrap answers into one result.

Every model call goes through the given StatelessChat, so each one is a single
[system, user] request and, on llama-server, the cache is erased after it.
Every step is written to the live feed (feed.py) for scripts/listen.py.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from character.feed import Feed, NullFeed
from character.inbox import deliver

from .effects import EffectLedger
from .judge import JudgeError, judge_pair
from .planner import Part, assign, split_task

NEUTRAL_SYSTEM = ("You are a capable assistant. You are doing one part of a larger task; "
                  "do only your part, well.")
MERGE_SYSTEM = ("You are an editor. You merge the parts of a task, written by different people, "
                "into one clear, complete answer. Keep what is specific and correct; remove "
                "repetition; do not invent facts.")
PART_MAX_TOKENS = 600
MERGE_MAX_TOKENS = 1200
PART_TEMPERATURE = 0.7


class OrchestratorError(RuntimeError):
    """The orchestrator cannot run as configured."""


@dataclass
class Agent:
    """One seated character and its own retriever."""
    character: Any       # character.character.Character
    retriever: Any       # character.retriever.Retriever over its own index

    @property
    def character_id(self) -> str:
        return self.character.character_id

    @property
    def slot(self) -> str:
        return self.character.node_id


def part_prompt(task: str, part: Part) -> str:
    """The user message for a part; identical with and without the emowrap."""
    return (f"Overall task (for context only):\n{task.strip()}\n\n"
            f"Your part: {part.title}\n{part.instructions.strip()}\n\n"
            "Do only your part. Be concrete. Keep it under 300 words.")


class Orchestrator:
    def __init__(self, chat, agents: List[Agent], feed: Optional[Feed] = None,
                 k: int = 3, explore_weight: float = 1.0, seed: Optional[int] = None) -> None:
        if len(agents) != 3:
            raise OrchestratorError(f"the orchestrator needs exactly 3 characters; got {len(agents)}")
        ids = [a.character_id for a in agents]
        if len(set(ids)) != len(ids):
            raise OrchestratorError(f"each slot needs a different character; got {ids}")
        self.chat = chat
        self.agents = {a.character_id: a for a in agents}
        self.ledgers = {a.character_id: EffectLedger(a.character) for a in agents}
        self.feed = feed or NullFeed()
        self.k = k
        self.explore_weight = explore_weight
        self.rng = random.Random(seed)

    def _sample_effect(self, cid: str, category: str) -> float:
        post = self.ledgers[cid].posterior(category)
        return self.rng.gauss(post.mean, post.sd)

    def run(self, task: str, task_id: str) -> Dict[str, Any]:
        t0 = time.time()
        ops = {cid: deliver(a.character, self.chat, task_id, self.feed)
               for cid, a in self.agents.items()}

        characters = [a.character for a in self.agents.values()]
        parts = split_task(self.chat, task, characters)
        owners, detail = assign(parts, list(self.agents), self._sample_effect, self.explore_weight)
        self.feed.emit("orch_split", task=task_id,
                       parts=[{"title": p.title, "category": p.category, "character": cid,
                               "node": self.agents[cid].slot, **d}
                              for p, cid, d in zip(parts, owners, detail)])

        records = []
        for idx, (part, cid, why) in enumerate(zip(parts, owners, detail), 1):
            records.append(self._work(task, task_id, idx, part, self.agents[cid], ops[cid], why))

        merged = self._merge(task, records)
        return {"task_id": task_id, "task": task, "seconds": round(time.time() - t0, 1),
                "operator_messages": {cid: m for cid, m in ops.items() if m},
                "parts": records, "final": merged,
                "effects": {cid: led.summary() for cid, led in self.ledgers.items()},
                "chat_calls": getattr(self.chat, "calls", None)}

    def _work(self, task: str, task_id: str, idx: int, part: Part, agent: Agent,
              operator_messages: List[str], why: Dict[str, float]) -> Dict[str, Any]:
        cid = agent.character_id
        user = part_prompt(task, part)
        notes = agent.retriever.search(f"{part.title}. {part.instructions}", self.k) if self.k else []
        system = agent.character.system_message(notes, None, operator_messages)
        with_wrap, _ = self.chat.complete(system, user, temperature=PART_TEMPERATURE,
                                          max_tokens=PART_MAX_TOKENS)
        self.feed.emit("orch_part", task=task_id, part=idx, title=part.title,
                       character=cid, node=agent.slot, text=with_wrap)
        without_wrap, _ = self.chat.complete(NEUTRAL_SYSTEM, user, temperature=PART_TEMPERATURE,
                                             max_tokens=PART_MAX_TOKENS)
        record: Dict[str, Any] = {
            "part": idx, **part.as_dict(), "character": cid, "node": agent.slot,
            "assignment": why, "notes": [n.title for n in notes],
            "with_emowrap": with_wrap, "without_emowrap": without_wrap,
            "score_with": None, "score_without": None, "effect": None}
        try:
            v = judge_pair(self.chat, task, part.title, part.instructions, with_wrap, without_wrap)
        except JudgeError as e:
            record["judge_error"] = str(e)
            self.feed.emit("orch_judge_failed", task=task_id, part=idx, character=cid, error=str(e))
            return record                          # no score, no learning from this part
        record.update(score_with=v.score_with, score_without=v.score_without,
                      effect=round(v.effect, 4), judge_raw=list(v.raw))
        self.feed.emit("orch_judge", task=task_id, part=idx, character=cid,
                       score_with=v.score_with, score_without=v.score_without, effect=v.effect)
        ledger = self.ledgers[cid]
        ledger.add({"task_id": task_id, "part": idx, "title": part.title,
                    "category": part.category, "score_with": v.score_with,
                    "score_without": v.score_without, "effect": round(v.effect, 4),
                    "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        post = ledger.posterior(part.category)
        self.feed.emit("orch_learn", task=task_id, character=cid, category=part.category,
                       mean=post.mean, sd=post.sd, n=post.n)
        return record

    def _merge(self, task: str, records: List[Dict[str, Any]]) -> str:
        body = "\n\n".join(f"## Part {r['part']}: {r['title']}\n{r['with_emowrap'].strip()}"
                           for r in records)
        user = (f"Task:\n{task.strip()}\n\nThe three parts:\n\n{body}\n\n"
                "Merge them into one answer to the task.")
        merged, _ = self.chat.complete(MERGE_SYSTEM, user, temperature=0.3,
                                       max_tokens=MERGE_MAX_TOKENS)
        return merged
