"""
Asynchronous vector-ring daemon (one per pod).

Transport: length-prefixed (4-byte big-endian) protobuf frames over asyncio
TCP. Each pod receives from its upstream link (in_key) and forwards to its
downstream link (out_key), signing with a fresh per-link sequence number.

Rules enforced here:
  - Undecodable frames are dropped (counted), never crash the listener.
  - HMAC-SHA256 verify on every inbound packet (constant-time); bad -> drop.
  - Freshness: the signed timestamp must be within max_skew_ms of local time.
  - Per-link monotonic sequence; replay / out-of-order (seq <= last) -> drop.
    The sender's sequence tracks wall-clock ms (seq = max(last+1, now_ms)), so
    it keeps increasing across sender restarts; a restarted receiver relies on
    the freshness window plus a cache of recently seen signatures.
  - Shape/value check: vector_dim == len(z) == configured dim, all finite.
  - Delta-gating: forward only when ||z_out - z_in|| >= epsilon (idle
    short-circuit), so a coherent ring falls quiet instead of spinning.
  - Optional max_forwards loop guard (0 = unlimited).
  - Vectors only: assert_vector_only() on receive and build.
"""

import asyncio
import struct
import time
from typing import Optional

import numpy as np

from . import packet as P
from . import ring_pb2
from .config import RingConfig

_LEN = struct.Struct(">I")


async def _read_frame(reader: asyncio.StreamReader) -> Optional[bytes]:
    hdr = await reader.readexactly(_LEN.size)
    (n,) = _LEN.unpack(hdr)
    if n <= 0 or n > (8 << 20):          # 8 MiB sanity bound
        raise ValueError(f"bad frame length {n}")
    return await reader.readexactly(n)


async def _write_frame(writer: asyncio.StreamWriter, body: bytes) -> None:
    writer.write(_LEN.pack(len(body)) + body)
    await writer.drain()


class RingDaemon:
    def __init__(self, cfg: RingConfig, transform: Optional[P.VectorTransform] = None):
        self.cfg = cfg
        self.transform = transform or P.VectorTransform(
            dim=cfg.dim, affect_dim=cfg.affect_dim,
            alpha=cfg.alpha, beta=cfg.beta, gamma=cfg.gamma, lambda_e=cfg.lambda_e)
        self._server: Optional[asyncio.AbstractServer] = None
        self._out_seq = 0
        self._last_in_seq = -1
        self._seen: dict = {}            # hmac -> ts_ms, within the freshness window
        self._forwards = 0
        # counters for observability / tests
        self.rx_ok = 0
        self.rx_bad_hmac = 0
        self.rx_replay = 0
        self.rx_stale = 0
        self.rx_malformed = 0
        self.gated = 0
        self.tx = 0

    # ---------- lifecycle ----------
    async def start(self) -> int:
        self._server = await asyncio.start_server(
            self._on_inbound, self.cfg.listen_host, self.cfg.listen_port)
        port = self._server.sockets[0].getsockname()[1]
        self._log(f"listening on {self.cfg.listen_host}:{port}; "
                  f"peer={self.cfg.peer_host}:{self.cfg.peer_port}")
        return port

    async def stop(self) -> None:
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    # ---------- inbound ----------
    async def _on_inbound(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                try:
                    body = await _read_frame(reader)
                except (asyncio.IncompleteReadError, ValueError):
                    break
                if body is None:
                    break
                await self._handle(body)
        finally:
            writer.close()

    async def _handle(self, body: bytes) -> None:
        try:
            pkt = ring_pb2.RingPacket.FromString(body)
            P.assert_vector_only(pkt)
        except Exception as e:                           # DecodeError, extra fields
            self.rx_malformed += 1
            self._log(f"DROP: malformed frame ({type(e).__name__})")
            return
        if not P.verify(self.cfg.in_key, pkt):
            self.rx_bad_hmac += 1
            self._log("DROP: bad HMAC")
            return
        now_ms = int(time.time() * 1000)
        if abs(now_ms - pkt.timestamp_unix_ms) > self.cfg.max_skew_ms:
            self.rx_stale += 1
            self._log(f"DROP: stale/future timestamp (skew {now_ms - pkt.timestamp_unix_ms} ms)")
            return
        self._seen = {h: t for h, t in self._seen.items() if now_ms - t <= self.cfg.max_skew_ms}
        if pkt.sequence_num <= self._last_in_seq or pkt.hmac_sha256 in self._seen:
            self.rx_replay += 1
            self._log(f"DROP: replay/out-of-order seq={pkt.sequence_num} <= {self._last_in_seq}")
            return
        try:
            z_in = P.fp16_bytes_to_vec(pkt.z_out_fp16)  # upstream z_out is our z_in
        except ValueError:
            z_in = None
        if (z_in is None or pkt.vector_dim != self.cfg.dim or z_in.shape[0] != self.cfg.dim
                or not np.isfinite(z_in).all()):
            self.rx_malformed += 1
            self._log(f"DROP: bad vector (dim={pkt.vector_dim}, "
                      f"len={None if z_in is None else z_in.shape[0]}, want {self.cfg.dim})")
            return
        self._last_in_seq = pkt.sequence_num
        self._seen[pkt.hmac_sha256] = pkt.timestamp_unix_ms
        self.rx_ok += 1

        z_out, delta = self.transform(z_in)
        if not np.isfinite(z_out).all() or not np.isfinite(delta):
            self.rx_malformed += 1
            self._log("DROP: transform produced non-finite output")
            return

        if delta < self.cfg.epsilon:                     # delta-gating
            self.gated += 1
            self._log(f"idle short-circuit (delta={delta:.4g} < eps={self.cfg.epsilon})")
            return
        if self.cfg.max_forwards and self._forwards >= self.cfg.max_forwards:
            self._log("forward budget exhausted (loop guard)")
            return
        await self._forward(z_out, delta)

    # ---------- outbound ----------
    async def seed(self, z_vec) -> None:
        """Inject an initial vector onto the outbound link (origin of a cycle)."""
        import numpy as np
        z = np.asarray(z_vec, dtype=np.float32)
        await self._forward(z, float(np.linalg.norm(z)))

    async def _forward(self, z_out, delta: float) -> None:
        now_ms = int(time.time() * 1000)
        # Wall-clock-tracking sequence: still strictly increasing, and a
        # restarted sender resumes above its previous high-water mark.
        self._out_seq = max(self._out_seq + 1, now_ms)
        pkt = P.build_packet(self.cfg.out_key, self._out_seq, now_ms, z_out, delta)
        reader, writer = await asyncio.open_connection(self.cfg.peer_host, self.cfg.peer_port)
        try:
            await _write_frame(writer, pkt.SerializeToString())
            self.tx += 1
            self._forwards += 1
            self._log(f"TX seq={self._out_seq} delta={delta:.4g} -> "
                      f"{self.cfg.peer_host}:{self.cfg.peer_port}")
        finally:
            writer.close()

    def _log(self, msg: str) -> None:
        print(f"[ring {self.cfg.node_id}] {msg}", flush=True)


async def main() -> None:
    cfg = RingConfig.from_env()
    daemon = RingDaemon(cfg)
    await daemon.start()
    await asyncio.Event().wait()     # run forever


if __name__ == "__main__":
    asyncio.run(main())
