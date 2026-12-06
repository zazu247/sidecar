"""
Character library tool (characters/README.md).

  python scripts/characters.py list                      library, cast, state on disk
  python scripts/characters.py new my_character          copy characters/_TEMPLATE
  python scripts/characters.py validate [id ...]         all characters + slots.yaml by default
  python scripts/characters.py assign node_b my_character   edit slots.yaml (one line)
  python scripts/characters.py show node_b               print the rendered system prompt
"""

import argparse
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "emomas"), ROOT]

from character.character import (SLOTS, CharacterSpecError, _ID, library_ids,  # noqa: E402
                                 parse_spec, read_slots, render_prompt)

LIB = os.path.join(ROOT, "characters")


def _spec(cid):
    p = os.path.join(LIB, cid, "character.md")
    with open(p, "r", encoding="utf-8") as fh:
        return parse_spec(fh.read(), os.path.relpath(p, ROOT), cid)


def cmd_list(_):
    cast = read_slots(ROOT)
    print("slots.yaml: " + ", ".join(f"{s}={cast[s]}" for s in SLOTS))
    print(f"\n{'character':24} {'version':8} {'status':13} {'notes':5}  seated in")
    for cid in library_ids(ROOT):
        try:
            sp = _spec(cid)
            ver, st = sp["version"], sp["status"]
        except CharacterSpecError:
            ver, st = "?", "INVALID"
        n = len([f for f in os.listdir(os.path.join(LIB, cid, "notes")) if f.endswith(".md")]) \
            if os.path.isdir(os.path.join(LIB, cid, "notes")) else 0
        seats = [s for s in SLOTS if cast[s] == cid]
        print(f"{cid:24} {ver:8} {st:13} {n:5}  {', '.join(seats) or '-'}")
    print("\nstate on disk (mem_banks/<slot>/<character>):")
    mb = os.path.join(ROOT, "mem_banks")
    for s in SLOTS:
        d = os.path.join(mb, s)
        for cid in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            sj = os.path.join(d, cid, "state.json")
            if not os.path.exists(sj):
                continue
            with open(sj, encoding="utf-8") as fh:
                own = json.load(fh).get("owner", {})
            have = [x for x in ("emotion_model.json", "rag", "wins.jsonl") if os.path.exists(os.path.join(d, cid, x))]
            print(f"  {s}/{cid:22} v{own.get('version')}  {', '.join(have) or '(empty)'}")
    return 0


def cmd_new(a):
    if not _ID.match(a.id):
        print(f"id must match {_ID.pattern}")
        return 2
    dst = os.path.join(LIB, a.id)
    if os.path.exists(dst):
        print(f"{dst} already exists")
        return 2
    shutil.copytree(os.path.join(LIB, "_TEMPLATE"), dst)
    p = os.path.join(dst, "character.md")
    with open(p, "r", encoding="utf-8") as fh:
        s = fh.read()
    s = re.sub(r"^id: my_character\b", f"id: {a.id}", s, count=1, flags=re.M)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(s)
    print(f"created {os.path.relpath(dst, ROOT)}; edit character.md and notes/, then: "
          f"python scripts/characters.py validate {a.id}")
    return 0


def cmd_validate(a):
    ids = a.ids or library_ids(ROOT)
    bad = 0
    for cid in ids:
        try:
            sp = _spec(cid)
            print(f"OK       {cid} v{sp['version']} ({sp['status']})")
        except (CharacterSpecError, FileNotFoundError) as e:
            bad += 1
            print(f"INVALID  {e}")
    if not a.ids:
        try:
            cast = read_slots(ROOT)
            for s in SLOTS:
                if cast[s] not in library_ids(ROOT):
                    bad += 1
                    print(f"INVALID  slots.yaml: {s} -> {cast[s]!r} is not in the library")
            print("OK       slots.yaml: " + ", ".join(f"{s}={cast[s]}" for s in SLOTS) if not bad else "")
        except CharacterSpecError as e:
            bad += 1
            print(f"INVALID  {e}")
    return 1 if bad else 0


def cmd_assign(a):
    if a.slot not in SLOTS:
        print(f"slot must be one of {SLOTS}")
        return 2
    _spec(a.id)                                          # must be valid before it is seated
    p = os.path.join(ROOT, "slots.yaml")
    with open(p, "r", encoding="utf-8") as fh:
        s = fh.read()
    s2, n = re.subn(rf"^{a.slot}:\s*\S+", f"{a.slot}: {a.id}", s, count=1, flags=re.M)
    if n != 1:
        print(f"could not find '{a.slot}:' in slots.yaml")
        return 2
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(s2)
    print(f"{a.slot} -> {a.id}. For the docker stack also run: python scripts/apply_slots.py")
    return 0


def cmd_show(a):
    cid = read_slots(ROOT)[a.slot] if not a.id else a.id
    print(render_prompt(_spec(cid), a.slot))
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("new")
    p.add_argument("id")
    p = sub.add_parser("validate")
    p.add_argument("ids", nargs="*")
    p = sub.add_parser("assign")
    p.add_argument("slot")
    p.add_argument("id")
    p = sub.add_parser("show")
    p.add_argument("slot")
    p.add_argument("id", nargs="?")
    a = ap.parse_args(argv)
    return {"list": cmd_list, "new": cmd_new, "validate": cmd_validate,
            "assign": cmd_assign, "show": cmd_show}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
