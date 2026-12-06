"""
Pod side of outcome intake (proposals/pod_loop/DESIGN.md).

The reward channel is push-only, so a finished negotiation leaves the pod as a
file: one signed JSON per objective in this pod's own outbox volume (/outbox).
The verifier mounts every pod's outbox read-only and polls it
(verifier/intake.py); no network path from pod to verifier exists.

What the file holds: the objective id, the pod's role, the row id in the pod's
OWN dataset to harvest from, and the transcript (role, move, offer, text per
turn). It carries no manipulation rate and no reward: the verifier judges the
agreement and measures manipulation from the transcript itself.

Signed with this pod's reward key (the same HMAC and canonical JSON as the
reward channel). Written atomically: temp file in the same folder, then rename,
so the verifier never reads half a file.

Standard library only; the format must match verifier/intake.py (the loop
selftest checks the two against each other).
"""

import hashlib
import hmac
import json
import os
import secrets
import tempfile
import time
from typing import Dict, List, Optional

MAX_FILE = 256 * 1024
MAX_TURNS = 40
MAX_TEXT = 2000


def canonical(body: dict) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def file_name(objective_id: str) -> str:
    """Objective ids may hold ':' or '/'; the file name is a hash of the id."""
    return hashlib.sha256(objective_id.encode("utf-8")).hexdigest()[:32] + ".json"


def transcript_lines(history: List[Dict]) -> List[Dict]:
    """Only what the verifier needs from play_match's transcript."""
    return [{"turn": int(h["turn"]), "role": str(h["role"]), "move": str(h["move"]),
             "offer": None if h.get("offer") is None else float(h["offer"]),
             "text": str(h.get("text", ""))[:MAX_TEXT]}
            for h in history[:MAX_TURNS]]


def sign_outcome(outcome: Dict, key: bytes, node_id: str,
                 now_ms: Optional[int] = None, nonce: Optional[str] = None) -> bytes:
    body = {"v": 1, "kind": "outcome", "node_id": node_id,
            "ts_ms": int(time.time() * 1000) if now_ms is None else now_ms,
            "nonce": nonce or secrets.token_hex(16), "outcome": outcome}
    body["mac"] = hmac.new(key, canonical(body), hashlib.sha256).hexdigest()
    raw = canonical(body)
    if len(raw) > MAX_FILE:
        raise ValueError(f"outcome file too large ({len(raw)} bytes)")
    return raw


class Outbox:
    def __init__(self, path: str, key: bytes, node_id: str):
        self.path, self.key, self.node_id = path, key, node_id

    def write(self, objective_id: str, role: str, winning_scenario_id: str,
              history: List[Dict], claimed: Optional[Dict] = None) -> str:
        """claimed: the pod's own reading (agreement, agreed, turns), kept for
        the record only; the verifier recomputes it from the transcript."""
        outcome = {"objective_id": objective_id, "node_id": self.node_id, "role": role,
                   "winning_scenario_id": winning_scenario_id or "",
                   "transcript": transcript_lines(history), "claimed": claimed or {}}
        raw = sign_outcome(outcome, self.key, self.node_id)
        os.makedirs(self.path, exist_ok=True)
        dest = os.path.join(self.path, file_name(objective_id))
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=self.path)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, 0o644)        # the verifier reads it under another uid
            os.replace(tmp, dest)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return dest

    @classmethod
    def from_env(cls, node_id: str) -> Optional["Outbox"]:
        path = os.environ.get("OUTBOX_DIR", "")
        key_file = os.environ.get("REWARD_KEY_FILE", "")
        if not path or not key_file or not os.path.exists(key_file):
            return None
        txt = open(key_file, "r", encoding="utf-8").read().strip()
        try:
            key = bytes.fromhex(txt)
        except ValueError:
            key = txt.encode("utf-8")
        return cls(path, key, node_id)
