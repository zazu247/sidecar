"""
Where a match gets its situation (v2): the HOAH tool, with the card library as
fallback, and (optionally) a Bayesian skill card built on what HOAH returned.

    src = HoahSituationSource(make_client(cmd), cards, queues, draws_dir)
    card, info = src.next("node_c", query="glacial-steady; feeling neutral")
    ... play the match ...
    src.observe(info, result)        # updates the skill posterior if a kind card was played

Per match:
  1. Call HOAH (output="speech") with the opener slot, its draw count and the
     emotional query. The returned situation must pass the card validator.
  2. If HOAH fails (cannot start, errors, times out, returns an unplayable
     situation) and fallback is on, the slot's next library card is used, as
     before HOAH (cards.slot_queue + pick_card); `info["via"]` says which.
  3. With skill cards on: every skill in the response is registered in the
     slot's ledger (a new kind the first time). With probability `mix` the
     match plays a kind card instead: Thompson-chosen kind (skill_cards.py)
     built on the situation HOAH just returned.
     With --hoah-rows, each kind card played is also written as `skill_seed`
     dataset rows to the slot's own mem_banks/<slot>/hoah/skill_rows.jsonl.
  4. The draw is recorded (mem_banks/<slot>/card_draws.json), so the next
     match of that slot asks for the next situation: nothing is replayed.

Ring mode (parties=3): the round's first speaker asks for a THREE-sided
situation (`parties: 3` in the request; its draws are counted apart, in
ring_draws.json), and the fallback is its next three-sided library card. Skill
cards are built for two-sided cards only, so a ring round plays the situation
as HOAH returned it (the skills are still registered in the ledger).
"""

from __future__ import annotations

import json
import os
import random
import zlib
from typing import Any, Dict, List, Optional, Tuple

from character import cards as cardlib
from character.cards import Card, CardError

from .contract import HoahError, parse_response
from .skill_cards import SkillLedger, build_skill_card, match_credit, skill_seed_rows

SKILL_MIX = 0.34          # about one match in three plays a skill card


def emotional_query(spec: Dict[str, Any]) -> str:
    """The default emotional query for a character: its emotional register,
    disposition and preferred emotions (character.md front matter)."""
    parts = [str(spec.get("emotional_register") or "").strip(), str(spec.get("disposition") or "").strip()]
    pref = [str(e) for e in spec.get("preferred_emotions") or []]
    q = "; ".join(p for p in parts if p)
    if pref:
        q += ("; " if q else "") + "feeling " + " and ".join(pref)
    return q or "neutral"


class HoahSituationSource:
    def __init__(self, client, cards: Dict[str, Card], queues: Dict[str, List[str]], draws_dir: str,
                 fallback: bool = True, skill_cards: bool = False, mix: float = SKILL_MIX,
                 seed: int = 0, export_rows: bool = False, log=print):
        self.client, self.cards, self.queues, self.draws_dir = client, cards, queues, draws_dir
        self.fallback, self.skill_cards, self.mix, self.seed = fallback, skill_cards, mix, seed
        self.export_rows = export_rows
        self.log = log

    def _library(self, slot: str, draw: int, tier: Optional[int], parties: int = 2) -> Card:
        return cardlib.pick_card(cardlib.slot_queue(slot, self.cards, self.queues, tier=tier,
                                                    parties=parties), draw)

    def next(self, slot: str, query: str, tier: Optional[int] = None,
             parties: int = 2) -> Tuple[Card, Dict[str, Any]]:
        draw = cardlib.next_draw(self.draws_dir, slot, parties)
        info: Dict[str, Any] = {"slot": slot, "draw": draw, "query": query, "via": "hoah",
                                "client": getattr(self.client, "id", "?"), "skills": [],
                                "speech": None, "fallback_reason": None, "kind": None,
                                "parties": parties}
        args: Dict[str, Any] = {"query": query, "output": "speech", "slot": slot, "draw": draw}
        if tier is not None:
            args["tier"] = tier
        if parties != 2:
            args["parties"] = parties
        res = None
        try:
            res = parse_response(self.client.call(args))
            card = res.card
            if card.parties != parties:
                raise HoahError(f"asked for a {parties}-sided situation, got {card.parties} sides "
                                f"({card.id})")
            info["speech"] = res.speech
            info["skills"] = [s.name for s in res.skills]
            info["source"] = res.source
        except HoahError as e:
            if not self.fallback:
                raise
            card = self._library(slot, draw, tier, parties)
            res = None
            info["via"], info["fallback_reason"] = "library-fallback", str(e)[:300]
            self.log(f"  [hoah] {slot}: HOAH failed ({str(e)[:120]}); library card {card.id}")
        if self.skill_cards and res is not None:
            if parties == 2:
                card = self._maybe_kind(slot, draw, card, res.skills, info)
            else:                       # ring: register the skills, play the situation as is
                ledger = SkillLedger(self.draws_dir, slot)
                new = [s.name for s in res.skills if ledger.observe(s)]
                if new:
                    info["new_kinds"] = new
                ledger.save()
        cardlib.record_draw(self.draws_dir, slot, card.id, parties)
        info["card"], info["base_card"] = card.id, info.get("base_card", card.id)
        return card, info

    def _maybe_kind(self, slot: str, draw: int, base: Card, skills, info) -> Card:
        ledger = SkillLedger(self.draws_dir, slot)
        new = [s.name for s in skills if ledger.observe(s)]
        if new:
            info["new_kinds"] = new
        ledger.save()
        rng = random.Random((self.seed * 1_000_003) ^ zlib.crc32(f"{slot}:{draw}".encode()))
        if not ledger.skills or rng.random() >= self.mix:
            return base
        tried: List[str] = []
        while len(tried) < len(ledger.skills):
            name = ledger.pick(rng, allowed=[n for n in ledger.skills if n not in tried])
            tried.append(name)
            try:
                card = build_skill_card(base, ledger.skill(name))
            except CardError as e:
                self.log(f"  [hoah] {slot}: skill {name} does not fit {base.id} ({str(e)[:100]})")
                continue
            info["kind"], info["base_card"] = name, base.id
            info["card_path"] = ledger.save_card(card, name)
            if self.export_rows:
                self._export_rows(ledger, card, name)
            return card
        return base

    @staticmethod
    def _export_rows(ledger: SkillLedger, card: Card, name: str) -> None:
        """skill_seed rows for the slot's own dataset, as JSONL beside its ledger
        (mem_banks/<slot>/hoah/skill_rows.jsonl); the pod loads them into its own
        emomas_master_dataset. Off unless --hoah-rows."""
        from dataclasses import asdict
        with open(os.path.join(ledger.dir, "skill_rows.jsonl"), "a", encoding="utf-8") as fh:
            for r in skill_seed_rows(card, name, ledger.posterior(name), ledger.slot):
                d = asdict(r)
                d.pop("embedding", None)
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    def observe(self, info: Dict[str, Any], result: Dict[str, Any]) -> Optional[Tuple[float, float]]:
        """After the match: update the played kind's Beta posterior."""
        name = info.get("kind")
        if not name:
            return None
        ledger = SkillLedger(self.draws_dir, info["slot"])
        ledger.update(name, match_credit(result), info.get("card", ""))
        ledger.save()
        return ledger.posterior(name)
