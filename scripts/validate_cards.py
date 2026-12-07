"""
Check every situation card (emomas/data/cards/<family>/<id>.yaml) and the slot
queues; print each card's deal zone. Exit 1 on any problem.

  python scripts/validate_cards.py            # all cards, one line each
  python scripts/validate_cards.py -v salvage_01   # one card: issues, points, zone packages
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "emomas"), ROOT]

from character import cards as cl  # noqa: E402


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", metavar="CARD_ID", help="show one card in full")
    a = ap.parse_args(argv)
    bad = 0
    cards = {}
    for path in cl.card_paths():
        try:
            c = cl.load_card(path)
            cards[c.id] = c
        except (cl.CardError, KeyError, TypeError, ValueError) as e:
            bad += 1
            print(f"FAIL {os.path.relpath(path, ROOT)}: {e}")
            continue
        total = 1
        for i in c.issues:
            total *= len(i.options)
        z = c.zone()
        print(f"ok   {c.family:12} {c.id:16} tier {c.tier}  {len(c.issues)} issues  zone {len(z):3}/{total:<4}"
              f" floors {'/'.join(f'{c.sides[k].reservation:g}' for k in c.keys)}"
              f"  {c.turns} turns  {len(c.events)} events  {c.title}")
    queues = cl.read_queues()
    fams = {c.family for c in cards.values()}
    seen = {}
    for slot, fl in queues.items():
        for f in fl:
            if f not in fams:
                bad += 1
                print(f"FAIL queues.yaml: {slot} lists family {f!r}, which has no cards")
            if f in seen:
                bad += 1
                print(f"FAIL queues.yaml: family {f!r} is in both {seen[f]} and {slot} (a round could repeat a card)")
            seen[f] = slot
    # ring mode (one three-way negotiation per round): the first speaker draws
    # the round's three-sided card from its own queue
    from character import schedule
    first = schedule.RING[0]
    try:
        n3 = len(cl.slot_queue(first, cards, queues, parties=3))
        print(f"ring: {first} opens each round; {n3} three-sided card(s) in its queue")
    except cl.CardError as e:
        bad += 1
        print(f"FAIL ring: {e}")
    for f in sorted(fams - set(seen)):
        print(f"note family {f!r} is in no slot's queue")
    if a.verbose:
        c = cards.get(a.verbose)
        if not c:
            print(f"unknown card {a.verbose!r}")
            return 1
        print(f"\n{c.title} ({c.family}, tier {c.tier})\n{c.world}")
        for key, s in c.sides.items():
            print(f"\n{key}: {s.role}  floor (T_i) {s.reservation:g}  aim {s.aim:g}")
            for i in c.issues:
                print(f"  {i.key:18} " + ", ".join(f"{i.label(j)}={s.points[i.key][j]:g}"
                                                   for j in range(len(i.options))))
        print(f"\nzone packages ({' / '.join(k + ' pts' for k in c.keys)}):")
        for p in c.zone():
            print("  " + " / ".join(f"{c.sides[k].score(p):3g}" for k in c.keys) + f"  {c.describe(p)}")
    print(f"\n{len(cards)} cards, {len(fams)} families, {bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
