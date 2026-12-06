"""
Verifier side of the verifier -> pod reward channel
(proposals/reward_channel/DESIGN.md; pod side: emomas/reward_channel.py).

`NetworkDispatcher(...).sinks()` plugs into `ObjectiveVerifier(dispatch=...)`.
Each node's sink connects only to that node's host (which, in the container,
resolves only over that node's own reward_<x>_net) and signs with that node's
key only. The in-process default dispatch is unchanged and stays the test path.

Standard library only; the wire format must match emomas/reward_channel.py
(the selftest checks the two against each other).
"""

import dataclasses
import hashlib
import hmac
import json
import os
import secrets
import socket
import struct
import time
from typing import Callable, Dict, Optional, Tuple

from .command import Objective, RewardAndScrapeCommand

DEFAULT_PORT = 9200


class DeliveryError(RuntimeError):
    """The pod refused the command or could not be reached."""


def _canonical(body: dict) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_command(cmd, key: bytes, now_ms: Optional[int] = None,
                 nonce: Optional[str] = None, kind: str = "reward") -> bytes:
    """Canonical signed frame body for one command (no length prefix).
    kind "reward" (RewardAndScrapeCommand) keeps the original frame, with no
    kind field; "objective" (Objective) adds kind, which the MAC covers."""
    body = {"v": 1, "node_id": cmd.node_id,
            "ts_ms": int(time.time() * 1000) if now_ms is None else now_ms,
            "nonce": nonce or secrets.token_hex(16),
            "cmd": dataclasses.asdict(cmd)}
    if kind != "reward":
        body["kind"] = kind
    body["mac"] = hmac.new(key, _canonical(body), hashlib.sha256).hexdigest()
    return _canonical(body)


def send_frame(host: str, port: int, frame: bytes, timeout: float = 5.0) -> dict:
    """Send one frame, return the pod's {"ok", "reason"} reply."""
    with socket.create_connection((host, port), timeout=timeout) as s:
        s.sendall(struct.pack(">I", len(frame)) + frame)
        (n,) = struct.unpack(">I", _recv_exact(s, 4))
        if n > 64 * 1024:
            raise DeliveryError("reply too large")
        return json.loads(_recv_exact(s, n).decode("utf-8"))


def _recv_exact(s: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise DeliveryError("connection closed before reply")
        buf += chunk
    return buf


def load_key(path: str) -> bytes:
    txt = open(path, "r", encoding="utf-8").read().strip()
    try:
        return bytes.fromhex(txt)
    except ValueError:
        return txt.encode("utf-8")


class NetworkDispatcher:
    """routes: node_id -> (host, port, key). One route per node, no broadcast."""

    def __init__(self, routes: Dict[str, Tuple[str, int, bytes]], timeout: float = 5.0):
        self.routes = dict(routes)
        self.timeout = timeout

    def sinks(self) -> Dict[str, Callable[[RewardAndScrapeCommand], dict]]:
        return {n: (lambda cmd, _n=n: self.deliver(_n, cmd)) for n in self.routes}

    def deliver(self, node_id: str, cmd: RewardAndScrapeCommand) -> dict:
        return self._send(node_id, cmd, "reward")

    def assign(self, node_id: str, obj: Objective) -> dict:
        """Push the node's next negotiation objective (pod loop). The pod accepts
        it or refuses (busy, unsupported dataset); it never answers with an outcome."""
        return self._send(node_id, obj, "objective")

    def _send(self, node_id: str, cmd, kind: str) -> dict:
        if cmd.node_id != node_id:
            raise DeliveryError(f"command for {cmd.node_id!r} routed to {node_id!r}")
        host, port, key = self.routes[node_id]
        try:
            reply = send_frame(host, port, sign_command(cmd, key, kind=kind), self.timeout)
        except OSError as e:
            raise DeliveryError(f"{node_id}: unreachable: {e}") from e
        if not reply.get("ok"):
            raise DeliveryError(f"{node_id}: rejected: {reply.get('reason')}")
        return reply

    @classmethod
    def from_env(cls) -> "NetworkDispatcher":
        """REWARD_NODES=node_a,node_b,node_c; host = node id; key from
        $REWARD_KEY_DIR/reward_<suffix> (Docker secrets reward_a/b/c)."""
        nodes = [n for n in os.environ.get("REWARD_NODES", "node_a,node_b,node_c").split(",") if n]
        key_dir = os.environ.get("REWARD_KEY_DIR", "/run/secrets")
        port = int(os.environ.get("REWARD_PORT", str(DEFAULT_PORT)))
        routes = {}
        for n in nodes:
            suffix = n.split("_", 1)[-1]
            routes[n] = (n, port, load_key(os.path.join(key_dir, f"reward_{suffix}")))
        return cls(routes)
