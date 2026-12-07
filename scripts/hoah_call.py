"""
Call any tool of the HOAH MCP server from the command line (starts
scripts/hoah_server.py over stdio, the way an MCP host would).

  python scripts/hoah_call.py HOAH query="worried about rent" slot=node_c draw=0
  python scripts/hoah_call.py HOAH query="furious" slot=node_a draw=0 output=packets
  python scripts/hoah_call.py run_character_loop rounds=1 skill_cards=true wait=true
  python scripts/hoah_call.py character_loop_status
  python scripts/hoah_call.py character_log_configure enabled=true characters=grace,node_b raw=true
  python scripts/hoah_call.py character_log_read characters=grace limit=20

Values: true/false, integers and decimals are converted; for list arguments
(characters, exclude) give comma-separated items. A background loop run lives
as long as its server, so run_character_loop here needs wait=true (an MCP host
that keeps the server open can poll character_loop_status instead).
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "emomas"), ROOT]

from hoah.client import StdioHoahClient  # noqa: E402
from hoah.contract import HoahError  # noqa: E402

LISTS = {"characters", "exclude"}


def value(k: str, v: str):
    if k in LISTS:
        return [x.strip() for x in v.split(",") if x.strip()]
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    name, args = argv[0], {}
    for kv in argv[1:]:
        k, sep, v = kv.partition("=")
        if not sep:
            print(f"expected key=value, got {kv!r}")
            return 2
        args[k] = value(k, v)
    c = StdioHoahClient([sys.executable, os.path.join(ROOT, "scripts", "hoah_server.py")], timeout=24 * 3600)
    try:
        print(json.dumps(c.call_tool(name, args), indent=1, ensure_ascii=False))
    except HoahError as e:
        print(f"error: {e}")
        return 1
    finally:
        c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
