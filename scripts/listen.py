"""
Listen to the characters: follow the live feed and print (or speak) it.

  python scripts/listen.py                    # follow new events, like `tail -f`
  python scripts/listen.py --replay 50        # show the last 50 events first
  python scripts/listen.py --who grace        # only one character (id or slot)
  python scripts/listen.py --thoughts         # also show each private evaluation line
  python scripts/listen.py --speak            # read spoken lines aloud
  python scripts/listen.py --once --replay 20 # print the last 20 events and exit

Run it in a second terminal while scripts/run_experiment.py,
scripts/run_character_match.py or scripts/orchestrate.py runs. The feed is
written by those scripts (emomas/character/feed.py); this script only reads it.

Speech (--speak): on Windows it uses the built-in System.Speech voices through
one PowerShell process (no install), giving each character its own voice where
several voices are installed. Elsewhere it uses pyttsx3 if installed, else
`say` (macOS) or `espeak`. Lines are queued and spoken in order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, TextIO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "emomas"), ROOT]

from character.feed import feed_path  # noqa: E402

POLL_SECONDS = 0.5
SPOKEN_KINDS = ("hoah", "turn", "reply", "orch_part")

_COLORS = {"grey": "\033[90m", "bold": "\033[1m", "cyan": "\033[36m", "yellow": "\033[33m",
           "green": "\033[32m", "magenta": "\033[35m", "reset": "\033[0m"}


# ------------------------------------------------------------------ formatting
class Style:
    def __init__(self, color: bool) -> None:
        self.color = color

    def __call__(self, name: str, text: str) -> str:
        if not self.color:
            return text
        return f"{_COLORS[name]}{text}{_COLORS['reset']}"


def _clock(ts: str) -> str:
    return ts[11:19] if isinstance(ts, str) and len(ts) >= 19 else "--:--:--"


def _pct(x: Optional[float]) -> str:
    return "" if x is None else f" {float(x):.0%}"


def format_event(ev: Dict[str, Any], style: Style, thoughts: bool = False) -> Optional[str]:
    """One event -> printable text, or None for events not worth a line."""
    kind = ev.get("kind")
    t = style("grey", _clock(ev.get("ts", "")))
    if kind == "run_start":
        cast = ", ".join(f"{s}={c}" for s, c in (ev.get("cast") or {}).items())
        return f"{t} {style('bold', '== run ' + str(ev.get('run')))} ({ev.get('source')}) cast: {cast}"
    if kind == "match_start":
        c, d = ev.get("creditor") or {}, ev.get("debtor") or {}
        title = f"-- {c.get('character')} (creditor) vs {d.get('character')} (debtor)"
        return f"\n{t} {style('bold', title)}  lap {ev.get('lap')}, scenario {ev.get('scenario')}"
    if kind == "turn":
        head = (f"{style('cyan', str(ev.get('character')))} feels {style('yellow', str(ev.get('emotion')))}"
                f"{_pct(ev.get('emotion_confidence'))}")
        if ev.get("read") not in (None, "none"):
            head += f", reads them as {ev['read']}{_pct(ev.get('read_confidence'))}"
        if ev.get("pressure") is not None:
            head += f", pressure {ev['pressure']}"
        move = (f"offer {ev['offer']:g}" if isinstance(ev.get("offer"), (int, float))
                else str(ev.get("move") or ""))
        out = f"{t} {head}\n         \"{(ev.get('text') or '').strip()}\" [{move}]"
        if thoughts and ev.get("thought"):
            out += "\n         " + style("grey", "(private) " + str(ev["thought"]).replace("\n", " "))
        return out
    if kind == "match_end":
        scores = ev.get("scores") or {}
        parts = [f"{s.get('character')} reward {s.get('reward')}" for s in scores.values()]
        result = f"agreed at {ev['agreed']:g}" if ev.get("agreement") else "no agreement"
        return f"{t} {style('green', '== ' + result)} after {ev.get('turns')} turns; " + "; ".join(parts)
    if kind == "hoah":
        how = ev.get("via") or "hoah"
        kind_s = f", skill card: {ev['skill_kind']}" if ev.get("skill_kind") else ""
        return (f"{t} {style('magenta', 'HOAH')} ({how}{kind_s}) for {ev.get('node')}, "
                f"query \"{ev.get('query')}\":\n         \"{(ev.get('text') or '').strip()[:600]}\"")
    if kind == "message":
        return f"{t} {style('magenta', 'to ' + str(ev.get('character')))}: \"{ev.get('text')}\""
    if kind == "reply":
        return f"{t} {style('magenta', str(ev.get('character')) + ' replies')}: \"{ev.get('text')}\""
    if kind == "orch_split":
        lines = [f"{t} {style('bold', '== task split into 3 parts')}"]
        for p in ev.get("parts", []):
            lines.append(f"         {p.get('character')} <- [{p.get('category')}] {p.get('title')}")
        return "\n".join(lines)
    if kind == "orch_part":
        return (f"{t} {style('cyan', str(ev.get('character')))} on \"{ev.get('title')}\":\n"
                f"         \"{(ev.get('text') or '').strip()[:600]}\"")
    if kind == "orch_judge":
        return (f"{t} judge: {ev.get('character')} with emowrap {ev.get('score_with')}/10, "
                f"without {ev.get('score_without')}/10, effect {ev.get('effect'):+.2f}")
    if kind == "orch_learn":
        return (f"{t} {ev.get('character')} [{ev.get('category')}] effect estimate now "
                f"{ev.get('mean'):+.2f} over {ev.get('n')} part(s)")
    if kind == "orch_final":
        return f"{t} {style('green', '== final answer written to')} {ev.get('path')}"
    if kind == "run_end":
        return f"{t} {style('bold', '== run ended')}"
    return None


def spoken_text(ev: Dict[str, Any]) -> Optional[str]:
    """What to say aloud for an event (None: stay silent)."""
    if ev.get("kind") not in SPOKEN_KINDS:
        return None
    text = (ev.get("text") or "").strip()
    return text[:600] or None


def matches_who(ev: Dict[str, Any], who: Optional[str]) -> bool:
    if not who:
        return True
    w = who.lower()
    slot = w if w.startswith("node_") else f"node_{w}"
    if ev.get("character") == w or ev.get("node") in (w, slot):
        return True
    if ev.get("kind") == "match_start":
        return any((ev.get(r) or {}).get("character") == w or (ev.get(r) or {}).get("node") == slot
                   for r in ("creditor", "debtor"))
    return ev.get("kind") in ("run_start", "run_end")


# ------------------------------------------------------------------ reading
def last_lines(path: str, n: int) -> List[str]:
    if n <= 0 or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.readlines()[-n:]


def follow(path: str, stop: threading.Event) -> Iterator[str]:
    """Yield lines appended to ``path`` from now on; survives the file being
    created later, truncated or replaced."""
    pos = os.path.getsize(path) if os.path.exists(path) else 0
    ident = _ident(path)
    buf = ""
    while not stop.is_set():
        if not os.path.exists(path):
            time.sleep(POLL_SECONDS)
            continue
        cur = _ident(path)
        size = os.path.getsize(path)
        if cur != ident or size < pos:        # replaced or truncated: start over
            ident, pos, buf = cur, 0, ""
        if size > pos:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                fh.seek(pos)
                buf += fh.read()
                pos = fh.tell()
            *complete, buf = buf.split("\n")
            for line in complete:
                if line.strip():
                    yield line
        else:
            time.sleep(POLL_SECONDS)


def _ident(path: str):
    try:
        st = os.stat(path)
        return (st.st_dev, st.st_ino)
    except OSError:
        return None


def parse(line: str) -> Optional[Dict[str, Any]]:
    try:
        ev = json.loads(line)
    except json.JSONDecodeError:
        return None
    return ev if isinstance(ev, dict) else None


# ------------------------------------------------------------------ speech
_PS_SPEAKER = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = @($s.GetInstalledVoices() | Where-Object { $_.Enabled } | ForEach-Object { $_.VoiceInfo.Name })
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
while ($null -ne ($line = [Console]::In.ReadLine())) {
  $parts = $line.Split("`t", 2)
  if ($parts.Count -lt 2) { continue }
  if ($voices.Count -gt 0) { $s.SelectVoice($voices[[int]$parts[0] % $voices.Count]) }
  $s.Speak($parts[1])
}
"""


def voice_index(name: str) -> int:
    """A stable small number per speaker, so each character keeps its voice."""
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest(), 16) % 1000


class Speaker:
    """Speaks queued lines in order on a background thread."""

    def __init__(self) -> None:
        self._q: "queue.Queue[Optional[tuple]]" = queue.Queue()
        self._say = self._backend()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _backend(self):
        if os.name == "nt":
            ps = shutil.which("powershell") or shutil.which("pwsh")
            if ps:
                proc = subprocess.Popen([ps, "-NoProfile", "-Command", _PS_SPEAKER],
                                        stdin=subprocess.PIPE, text=True, encoding="utf-8")

                def say(voice: int, text: str) -> None:
                    proc.stdin.write(f"{voice}\t{text}\n")
                    proc.stdin.flush()
                return say
        try:
            import pyttsx3  # optional
            engine = pyttsx3.init()
            voices = engine.getProperty("voices") or []

            def say(voice: int, text: str) -> None:
                if voices:
                    engine.setProperty("voice", voices[voice % len(voices)].id)
                engine.say(text)
                engine.runAndWait()
            return say
        except Exception:  # noqa: BLE001 - any failure means "not available"
            pass
        for exe in ("say", "espeak"):
            path = shutil.which(exe)
            if path:
                return lambda voice, text, p=path: subprocess.run([p, text], check=False)
        raise RuntimeError("no speech backend found: on Windows PowerShell is needed; "
                           "elsewhere install pyttsx3 (pip install pyttsx3) or espeak")

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            voice, text = item
            text = " ".join(text.split())              # one line, no tabs
            try:
                self._say(voice, text)
            except (OSError, ValueError, RuntimeError) as e:
                print(f"[listen] speech failed: {e}", file=sys.stderr, flush=True)

    def say(self, speaker: str, text: str) -> None:
        self._q.put((voice_index(speaker), text))

    def close(self) -> None:
        """Finish speaking everything queued, then stop."""
        self._q.put(None)
        self._thread.join()


# ------------------------------------------------------------------ main
def emit(line: str, args, style: Style, speaker: Optional[Speaker], out: TextIO) -> None:
    ev = parse(line)
    if ev is None or not matches_who(ev, args.who):
        return
    text = format_event(ev, style, thoughts=args.thoughts)
    if text:
        print(text, file=out, flush=True)
    if speaker:
        said = spoken_text(ev)
        if said:
            speaker.say(str(ev.get("character") or "narrator"), said)


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--feed", help="feed file (default: $SIDECAR_FEED or experiments/live/feed.jsonl)")
    ap.add_argument("--replay", type=int, default=0, metavar="N", help="first show the last N events")
    ap.add_argument("--once", action="store_true", help="do not follow; exit after --replay")
    ap.add_argument("--who", help="only this character id or slot (a, node_a)")
    ap.add_argument("--thoughts", action="store_true", help="show each private evaluation line")
    ap.add_argument("--speak", action="store_true", help="read spoken lines aloud")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args(argv)

    path = feed_path(args.feed)
    if os.name == "nt":
        os.system("")                              # turn on ANSI colours in the Windows console
    style = Style(color=not args.no_color and sys.stdout.isatty() and "NO_COLOR" not in os.environ)
    speaker = Speaker() if args.speak else None
    for line in last_lines(path, args.replay):
        emit(line, args, style, speaker, sys.stdout)
    if args.once:
        if speaker:
            speaker.close()
        return 0
    print(style("grey", f"[listen] following {path} (Ctrl+C to stop)"), flush=True)
    stop = threading.Event()
    try:
        for line in follow(path, stop):
            emit(line, args, style, speaker, sys.stdout)
    except KeyboardInterrupt:
        stop.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
