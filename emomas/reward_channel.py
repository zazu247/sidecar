"""
Pod side of the verifier -> pod reward channel (proposals/reward_channel/DESIGN.md).

The verifier pushes one signed RewardAndScrapeCommand per TCP connection over
this pod's own `reward_<x>_net`. The listener accepts it only if:
  1. the HMAC-SHA256 over the canonical frame matches this pod's reward key,
  2. the frame and the command are addressed to THIS node,
  3. the timestamp is within `max_skew_ms` of local time,
  4. the nonce has not been seen inside that window.
Only then is the sink for the frame's `kind` called:
  - "reward" (or no kind, the original frame): `sink(cmd)`, i.e.
    pod_entry.reward_sink -> local harvest;
  - "objective": `objective_sink(cmd)`, the pod loop taking its next
    negotiation objective (proposals/pod_loop/DESIGN.md).
`kind` is inside the MAC, so a reward cannot be replayed as an objective.
The channel stays push-only: the pod's reply is only {"ok", "reason"}; outcomes
leave the pod through its outbox volume (emomas/outbox.py), never this socket.

Wire: 4-byte big-endian length + JSON body; one JSON reply {"ok", "reason"}.
Standard library only, so the verifier side (verifier/net_dispatch.py) can
speak it without importing the pod.
"""

import hashlib
import hmac
import json
import os
import socket
import socketserver
import struct
import threading
import time
import types
from typing import Callable, Dict, Optional

MAX_FRAME = 64 * 1024
DEFAULT_PORT = 9200


class RewardRejected(ValueError):
    """A frame failed one of the channel checks; `reason` says which."""


def canonical(body: dict) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def mac_of(key: bytes, body: dict) -> str:
    unsigned = {k: v for k, v in body.items() if k != "mac"}
    return hmac.new(key, canonical(unsigned), hashlib.sha256).hexdigest()


def load_key(path: str) -> bytes:
    txt = open(path, "r", encoding="utf-8").read().strip()
    try:
        return bytes.fromhex(txt)          # gen-ring-secrets.sh writes hex
    except ValueError:
        return txt.encode("utf-8")


class NonceCache:
    """Nonces seen within the freshness window (older ones fail the time check)."""

    def __init__(self, window_ms: int):
        self.window_ms = window_ms
        self._seen: Dict[str, int] = {}
        self._lock = threading.Lock()

    def add_if_new(self, nonce: str, now_ms: int) -> bool:
        with self._lock:
            cutoff = now_ms - 2 * self.window_ms
            for n in [n for n, t in self._seen.items() if t < cutoff]:
                del self._seen[n]
            if nonce in self._seen:
                return False
            self._seen[nonce] = now_ms
            return True


KINDS = ("reward", "objective")


def verify_frame(raw: bytes, key: bytes, node_id: str, nonces: NonceCache,
                 max_skew_ms: int, now_ms: Optional[int] = None) -> dict:
    """Return the command dict of a reward frame, or raise RewardRejected."""
    kind, cmd = verify_frame_kind(raw, key, node_id, nonces, max_skew_ms, now_ms)
    if kind != "reward":
        raise RewardRejected("unexpected kind")
    return cmd


def verify_frame_kind(raw: bytes, key: bytes, node_id: str, nonces: NonceCache,
                      max_skew_ms: int, now_ms: Optional[int] = None):
    """Return (kind, command dict), or raise RewardRejected."""
    if len(raw) > MAX_FRAME:
        raise RewardRejected("frame too large")
    try:
        body = json.loads(raw.decode("utf-8"))
        mac = body["mac"]
        cmd = body["cmd"]
        ts_ms = int(body["ts_ms"])
        nonce = str(body["nonce"])
    except Exception:
        raise RewardRejected("malformed frame")
    if not isinstance(mac, str) or not hmac.compare_digest(mac, mac_of(key, body)):
        raise RewardRejected("bad mac")
    if body.get("node_id") != node_id or not isinstance(cmd, dict) or cmd.get("node_id") != node_id:
        raise RewardRejected("wrong node")
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    if abs(now_ms - ts_ms) > max_skew_ms:
        raise RewardRejected("stale timestamp")
    if not nonces.add_if_new(nonce, now_ms):
        raise RewardRejected("replayed nonce")
    kind = body.get("kind", "reward")
    if kind not in KINDS:
        raise RewardRejected("unknown kind")
    return kind, cmd


def read_frame(sock: socket.socket) -> bytes:
    head = _recv_exact(sock, 4)
    (n,) = struct.unpack(">I", head)
    if n > MAX_FRAME:
        raise RewardRejected("frame too large")
    return _recv_exact(sock, n)


def write_frame(sock: socket.socket, body: bytes) -> None:
    sock.sendall(struct.pack(">I", len(body)) + body)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise RewardRejected("short read")
        buf += chunk
    return buf


def bind_address(peer_host: str, attempts: int = 30, delay_s: float = 1.0) -> str:
    """This container's own IP on the network it shares with `peer_host`.

    A UDP connect sends nothing; it only makes the kernel pick the source
    address for that route. Binding there (not 0.0.0.0) keeps the listener off
    the ring/inference/cairn networks the pod also joins.
    """
    last = None
    for _ in range(attempts):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((socket.gethostbyname(peer_host), 9))
                return s.getsockname()[0]
        except OSError as e:          # peer not resolvable yet (DNS only for running containers)
            last = e
            time.sleep(delay_s)
    raise OSError(f"cannot find a route to {peer_host!r}: {last}")


class RewardListener:
    """Threaded TCP listener; one verified command per connection."""

    def __init__(self, node_id: str, key: bytes, sink: Callable, host: str,
                 port: int = DEFAULT_PORT, max_skew_ms: int = 30_000, log=print,
                 objective_sink: Optional[Callable] = None):
        self.node_id, self.key, self.sink = node_id, key, sink
        self.sinks = {"reward": sink, "objective": objective_sink}
        self.max_skew_ms = max_skew_ms
        self.nonces = NonceCache(max_skew_ms)
        self.log = log
        self.accepted = 0
        self.rejected: Dict[str, int] = {}
        outer = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                self.request.settimeout(5)
                outer._serve_one(self.request)

        socketserver.ThreadingTCPServer.allow_reuse_address = True
        self._server = socketserver.ThreadingTCPServer((host, port), Handler)
        self._server.daemon_threads = True
        self.address = self._server.server_address

    def _serve_one(self, sock: socket.socket) -> None:
        try:
            kind, cmd = verify_frame_kind(read_frame(sock), self.key, self.node_id,
                                          self.nonces, self.max_skew_ms)
            sink = self.sinks.get(kind)
            if sink is None:
                raise RewardRejected(f"no {kind} sink")
        except RewardRejected as e:
            reason = str(e)
            self.rejected[reason] = self.rejected.get(reason, 0) + 1
            self.log(f"[reward] {self.node_id}: DROP {reason}")
            _reply(sock, False, reason)
            return
        except OSError:
            return
        try:
            status = sink(types.SimpleNamespace(**cmd))
        except Exception as e:           # the frame was valid; the local harvest failed
            self.log(f"[reward] {self.node_id}: sink error {e}")
            _reply(sock, False, f"sink error: {type(e).__name__}")
            return
        if isinstance(status, dict) and status.get("ok") is False:   # sink refused (e.g. busy)
            self.log(f"[reward] {self.node_id}: {kind} refused: {status.get('reason')}")
            _reply(sock, False, str(status.get("reason", "refused")))
            return
        self.accepted += 1
        reason = (status or {}).get("reason", "harvested") if isinstance(status, dict) else "ok"
        _reply(sock, True, reason)

    def start(self) -> "RewardListener":
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.log(f"[reward] {self.node_id}: listening on {self.address[0]}:{self.address[1]}")
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _reply(sock, ok: bool, reason: str) -> None:
    try:
        write_frame(sock, canonical({"ok": ok, "reason": reason}))
    except OSError:
        pass


def from_env(sink: Callable, log=print,
             objective_sink: Optional[Callable] = None) -> Optional[RewardListener]:
    """Build the pod's listener from REWARD_* env vars; None if not configured."""
    key_file = os.environ.get("REWARD_KEY_FILE", "")
    if not key_file or not os.path.exists(key_file):
        log(f"[reward] REWARD_KEY_FILE not found ({key_file!r}); reward listener disabled")
        return None
    node_id = os.environ.get("NODE_ID", "node_?")
    host = os.environ.get("REWARD_LISTEN_HOST") or bind_address(
        os.environ.get("REWARD_PEER_HOST", "verifier"))
    return RewardListener(node_id, load_key(key_file), sink, host,
                          int(os.environ.get("REWARD_PORT", str(DEFAULT_PORT))),
                          int(os.environ.get("REWARD_MAX_SKEW_MS", "30000")), log,
                          objective_sink=objective_sink)
