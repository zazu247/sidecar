"""
Run the HOAH MCP server on stdio (emomas/hoah/server.py).

  python scripts/hoah_server.py                      # what run_character_match --hoah-cmd starts
  python scripts/hoah_server.py --cards DIR --skills FILE

Register it with any MCP host as a stdio server, e.g.
  {"command": "python", "args": ["scripts/hoah_server.py"]}
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "emomas"), ROOT]

from character import cards as cardlib  # noqa: E402
from hoah.server import SKILLS_FILE, HoahServer, LibraryBackend, serve_stdio  # noqa: E402


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default=cardlib.CARDS_DIR, help="card library (with queues.yaml)")
    ap.add_argument("--skills", default=SKILLS_FILE, help="skills catalog YAML")
    a = ap.parse_args(argv)
    serve_stdio(HoahServer(LibraryBackend(a.cards, a.skills)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
