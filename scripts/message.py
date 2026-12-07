"""
Message the characters between cycles.

  python scripts/message.py grace "Hold your line on day 30 this time."
  python scripts/message.py b "You conceded too early last match."
  python scripts/message.py all "Shorter replies, please."
  python scripts/message.py --list                 # every message, delivered or not, with replies
  python scripts/message.py --list grace

A message goes to the character's own inbox (mem_banks/<slot>/<character>/).
At the start of its next cycle (its next match, or its part of an orchestrated
task) the character replies once, in character, and the message is added to its
prompt for that cycle. Run `python scripts/listen.py` to hear the reply.

Who sits where: the cast of the run that is going on now (or last ran), taken
from the live feed, else slots.yaml. --slot-file-only ignores the feed. When
the two disagree the script says so: a message to a character that the next
run does not seat waits in its folder until that character sits again.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "emomas"), ROOT]

from character.character import read_slots  # noqa: E402
from character.feed import feed_path  # noqa: E402
from character.inbox import InboxError, history, latest_cast, post, resolve_mem_bank  # noqa: E402

SENDER = "operator"


def current_cast(use_feed: bool = True) -> Dict[str, str]:
    """The seated cast: the latest run's (from the feed) if any, else slots.yaml."""
    if use_feed:
        cast = latest_cast(feed_path())
        if cast:
            return cast
    return read_slots(ROOT)


def list_messages(targets: List[Dict[str, str]]) -> None:
    for t in targets:
        rows = history(t["mem_bank"])
        print(f"{t['slot']} / {t['character_id']}: {len(rows)} message(s)")
        for r in rows:
            d = r.get("delivery")
            state = f"delivered {d['delivered_at']} in {d['cycle']}" if d else "waiting"
            print(f"  [{r['at']}] {r['text']}\n    {state}")
            if d and d.get("reply"):
                print(f"    reply: {d['reply']}")


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="Message the characters between cycles.")
    ap.add_argument("target", nargs="?", help="character id, slot (a / node_a) or 'all'")
    ap.add_argument("text", nargs="*", help="the message (quote it)")
    ap.add_argument("--list", action="store_true", help="show messages and replies instead of sending")
    ap.add_argument("--slot-file-only", action="store_true",
                    help="use slots.yaml for who sits where, not the latest run in the feed")
    args = ap.parse_args(argv)

    cast = current_cast(use_feed=not args.slot_file_only)
    if not args.slot_file_only:
        try:
            planned = read_slots(ROOT)
        except Exception:                  # noqa: BLE001 - slots.yaml is only advisory here
            planned = None
        if planned and planned != cast:
            diff = ", ".join(f"{s}: {cast.get(s)} now, {planned.get(s)} in slots.yaml"
                             for s in sorted(set(cast) | set(planned)) if cast.get(s) != planned.get(s))
            print(f"note: the latest run's cast differs from slots.yaml ({diff}); messages go to "
                  "the latest run's cast. Use --slot-file-only to address slots.yaml instead.",
                  file=sys.stderr)
    try:
        targets = resolve_mem_bank(ROOT, args.target or "all", cast) if (args.list or args.target) else []
        if args.list:
            list_messages(targets)
            return 0
        if not args.target or not args.text:
            ap.error("give a target and a message, or --list")
        text = " ".join(args.text)
        for t in targets:
            if not os.path.isdir(t["mem_bank"]):
                print(f"note: {t['slot']}/{t['character_id']} has no state yet; "
                      "the message waits for its first cycle", file=sys.stderr)
            msg = post(t["mem_bank"], text, SENDER)
            print(f"queued for {t['character_id']} ({t['slot']}), id {msg.id}: "
                  "delivered at the start of its next cycle")
    except InboxError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
