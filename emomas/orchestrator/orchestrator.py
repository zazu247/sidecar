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

The measurement switches in config.py (all off by default) add a neutral
rewrite before judging, a blindness check, A/A noise pairs, several samples
per arm, a measured noise variance, and how rows with operator messages or a
fallback category enter the posterior. Each ledger row always records the
operator message and note counts, finish_reason per arm and a UTC time.
7. Merge: a neutral call merges the three emowrap answers into one result.

Every model call goes through the given StatelessChat, so each one is a single
[system, user] request and, on llama-server, the cache is erased after it.
Every step is written to the live feed (feed.py) for scripts/listen.py.
"""

from __future__ import annotations

import datetime as dt
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from character.feed import Feed, NullFeed
from character.inbox import deliver

from .config import MeasureConfig
from .effects import NOISE_VAR, EffectLedger, diagnostics, measured_noise_var
from .judge import JudgeError, blindness_check, judge_pair, normalise_answer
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
                 k: int = 3, explore_weight: float = 1.0, seed: Optional[int] = None,
                 measure: Optional[MeasureConfig] = None) -> None:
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
        self.measure = measure or MeasureConfig()
        self._has_messages: Dict[str, bool] = {}

    def noise_var(self) -> float:
        """Per-pair noise variance the posteriors use (config.noise)."""
        if self.measure.noise != "measured":
            return NOISE_VAR
        rows = [r for led in self.ledgers.values() for r in led.records()]
        return measured_noise_var(rows)[0]

    def posterior(self, cid: str, category: Optional[str]):
        return self.ledgers[cid].posterior(category, self.measure, self.noise_var(),
                                           with_messages=self._has_messages.get(cid, False))

    def _sample_effect(self, cid: str, category: str) -> float:
        post = self.posterior(cid, category)
        return self.rng.gauss(post.mean, post.sd)

    def run(self, task: str, task_id: str) -> Dict[str, Any]:
        t0 = time.time()
        ops = {cid: deliver(a.character, self.chat, task_id, self.feed)
               for cid, a in self.agents.items()}
        self._has_messages = {cid: bool(m) for cid, m in ops.items()}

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
                "effects": {cid: led.summary(self.measure, self.noise_var())
                            for cid, led in self.ledgers.items()},
                "measure": self.measure.as_dict(),
                "diagnostics": diagnostics(self.ledgers.values()),
                "chat_calls": getattr(self.chat, "calls", None)}

    def _answer(self, system: str, user: str) -> Tuple[str, Optional[str]]:
        text, info = self.chat.complete(system, user, temperature=PART_TEMPERATURE,
                                        max_tokens=PART_MAX_TOKENS)
        return text, (info or {}).get("finish_reason")

    def _for_judge(self, texts: List[str]) -> List[str]:
        """What the judge sees: the answers themselves, or their neutral rewrites."""
        if not self.measure.normalise:
            return texts
        return [normalise_answer(self.chat, t)[0] for t in texts]

    def _work(self, task: str, task_id: str, idx: int, part: Part, agent: Agent,
              operator_messages: List[str], why: Dict[str, float]) -> Dict[str, Any]:
        cid = agent.character_id
        m = self.measure
        user = part_prompt(task, part)
        notes = agent.retriever.search(f"{part.title}. {part.instructions}", self.k) if self.k else []
        system = agent.character.system_message(notes, None, operator_messages)
        with_arm, without_arm = [], []
        for i in range(m.samples):
            with_arm.append(self._answer(system, user))
            if i == 0:
                self.feed.emit("orch_part", task=task_id, part=idx, title=part.title,
                               character=cid, node=agent.slot, text=with_arm[0][0],
                               finish_reason=with_arm[0][1])
            without_arm.append(self._answer(NEUTRAL_SYSTEM, user))
        aa_extra = self._answer(NEUTRAL_SYSTEM, user) if m.aa_pairs else None

        record: Dict[str, Any] = {
            "part": idx, **part.as_dict(), "character": cid, "node": agent.slot,
            "assignment": why, "notes": [n.title for n in notes],
            "operator_messages": len(operator_messages),
            "with_emowrap": with_arm[0][0], "without_emowrap": without_arm[0][0],
            "finish_with": [f for _, f in with_arm], "finish_without": [f for _, f in without_arm],
            "score_with": None, "score_without": None, "effect": None}
        if m.samples > 1:
            record.update(with_samples=[t for t, _ in with_arm],
                          without_samples=[t for t, _ in without_arm])

        judged_with = self._for_judge([t for t, _ in with_arm])
        judged_without = self._for_judge([t for t, _ in without_arm])
        if m.normalise:
            record.update(judged_with=judged_with, judged_without=judged_without)
        try:
            verdicts = [judge_pair(self.chat, task, part.title, part.instructions, w, wo)
                        for w, wo in zip(judged_with, judged_without)]
        except JudgeError as e:
            record["judge_error"] = str(e)
            self.feed.emit("orch_judge_failed", task=task_id, part=idx, character=cid, error=str(e))
            return record                          # no score, no learning from this part
        n = len(verdicts)
        score_with = sum(v.score_with for v in verdicts) / n
        score_without = sum(v.score_without for v in verdicts) / n
        effect = round((score_with - score_without) / 10.0, 4)
        record.update(score_with=score_with, score_without=score_without, effect=effect,
                      judge_raw=[list(v.raw) for v in verdicts] if n > 1 else list(verdicts[0].raw))

        extra: Dict[str, Any] = {}
        if m.blind_check:
            extra["blind_correct"] = blindness_check(self.chat, judged_with[0], judged_without[0])
        if aa_extra is not None:
            aa_b = self._for_judge([aa_extra[0]])[0]
            try:
                aa = judge_pair(self.chat, task, part.title, part.instructions,
                                judged_without[0], aa_b)
                extra["aa_effect"] = round(aa.effect, 4)
            except JudgeError as e:
                extra["aa_effect"] = None
                record["aa_judge_error"] = str(e)
            extra["finish_aa"] = aa_extra[1]
        record.update(extra)
        self.feed.emit("orch_judge", task=task_id, part=idx, character=cid,
                       score_with=score_with, score_without=score_without, effect=effect, **extra)
        ledger = self.ledgers[cid]
        ledger.add({"task_id": task_id, "part": idx, "title": part.title,
                    "category": part.category, "category_fallback": part.category_fallback,
                    "score_with": score_with, "score_without": score_without, "effect": effect,
                    "samples": n, "operator_messages": len(operator_messages), "notes": len(notes),
                    "finish_with": record["finish_with"], "finish_without": record["finish_without"],
                    "normalised": m.normalise, **extra,
                    "at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
        post = self.posterior(cid, part.category)
        self.feed.emit("orch_learn", task=task_id, character=cid, category=part.category,
                       mean=post.mean, sd=post.sd, n=post.n, noise_var=self.noise_var())
        return record

    def _merge(self, task: str, records: List[Dict[str, Any]]) -> str:
        body = "\n\n".join(f"## Part {r['part']}: {r['title']}\n{r['with_emowrap'].strip()}"
                           for r in records)
        user = (f"Task:\n{task.strip()}\n\nThe three parts:\n\n{body}\n\n"
                "Merge them into one answer to the task.")
        merged, _ = self.chat.complete(MERGE_SYSTEM, user, temperature=0.3,
                                       max_tokens=MERGE_MAX_TOKENS)
        return merged
