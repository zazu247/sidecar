"""
Phase-3 ring verification. Run from emomas/:  python ring/selftest.py

Covers:
  - fp16 codec round-trip
  - HMAC sign/verify + tamper rejection (pure)
  - split-slice fusion shape + determinism
  - vector-only invariant (no text/ID fields)
  - 3-hop logical chain A->B->C->A (pure)
  - FULL socket loop A->B->C->A over asyncio TCP (real transport)
  - HMAC rejection over the socket
  - replay / out-of-order rejection over the socket
  - stale timestamps, wrong dimension, NaN and garbage frames dropped
  - replay after a receiver restart; sender sequence survives a restart
  - listener binds its upstream in-link address (RING_UPSTREAM_HOST)
"""

import os
import sys
import asyncio
import struct
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # emomas/ on path

import numpy as np
from ring import packet as P
from ring import ring_pb2
from ring.config import RingConfig
from ring.daemon import RingDaemon, _write_frame

D = 512
AFF = P.AFFECT_DIM


def _cfg(node, in_key, out_key, **kw):
    base = dict(node_id=node, listen_host="127.0.0.1", listen_port=0,
                peer_host="127.0.0.1", peer_port=0, in_key=in_key, out_key=out_key,
                dim=D, affect_dim=AFF, epsilon=0.0, alpha=1.0, beta=1.0, gamma=1.0,
                lambda_e=1.0, max_forwards=1)
    base.update(kw)
    return RingConfig(**base)


def pure_tests():
    # fp16 round-trip
    v = np.random.randn(D).astype(np.float32)
    assert P.fp16_bytes_to_vec(P.vec_to_fp16_bytes(v)).shape == (D,)

    # HMAC + tamper
    key = os.urandom(32)
    pkt = P.build_packet(key, 1, 123, v, 0.5)
    assert P.verify(key, pkt)
    bad = ring_pb2.RingPacket(); bad.CopyFrom(pkt)
    bad.z_out_fp16 = bad.z_out_fp16[:-2] + bytes([bad.z_out_fp16[-2] ^ 0xFF, bad.z_out_fp16[-1]])
    assert not P.verify(key, bad), "tamper not detected"
    assert not P.verify(os.urandom(32), pkt), "wrong key accepted"

    # vector-only invariant
    P.assert_vector_only(pkt)
    assert {f.name for f in ring_pb2.RingPacket.DESCRIPTOR.fields} <= (
        P._ALLOWED_FIELDS), "proto grew a disallowed field"

    # fusion shape + determinism + affect slice
    t = P.VectorTransform(dim=D, affect_dim=AFF)
    z1, d1 = t(v); z2, d2 = t(v)
    assert z1.shape == (D,) and np.allclose(z1, z2) and d1 == d2
    assert np.allclose(z1[-AFF:], np.full(AFF, 1.0 / AFF), atol=1e-3)

    # 3-hop logical chain (no sockets)
    kab, kbc, kca = os.urandom(32), os.urandom(32), os.urandom(32)
    z = v.copy(); seq = 0
    for key in (kab, kbc, kca):
        zo, dd = t(z)
        pk = P.build_packet(key, seq + 1, 1, zo, dd)
        assert P.verify(key, pk)
        z = P.fp16_bytes_to_vec(pk.z_out_fp16)
    print("  pure: fp16 / HMAC+tamper / vector-only / fusion / 3-hop chain  OK")


async def socket_loop_test():
    kab, kbc, kca = os.urandom(32), os.urandom(32), os.urandom(32)
    A = RingDaemon(_cfg("node_a", in_key=kca, out_key=kab))
    B = RingDaemon(_cfg("node_b", in_key=kab, out_key=kbc))
    C = RingDaemon(_cfg("node_c", in_key=kbc, out_key=kca))
    pa = await A.start(); pb = await B.start(); pc = await C.start()
    A.cfg.peer_port = pb; B.cfg.peer_port = pc; C.cfg.peer_port = pa

    seed = np.random.randn(D).astype(np.float32)
    await A.seed(seed)                      # A -> B -> C -> A

    # wait for the packet to come back to A
    for _ in range(100):
        if A.rx_ok >= 1:
            break
        await asyncio.sleep(0.02)

    assert B.rx_ok == 1 and C.rx_ok == 1 and A.rx_ok == 1, (A.rx_ok, B.rx_ok, C.rx_ok)
    assert B.tx == 1 and C.tx == 1, (B.tx, C.tx)
    total_forwards = A.tx + B.tx + C.tx     # seed(1) + B(1) + C(1) = 3
    assert total_forwards == 3, total_forwards
    print(f"  socket loop A->B->C->A: rx_ok=({A.rx_ok},{B.rx_ok},{C.rx_ok}) "
          f"forwards={total_forwards}  OK")

    # --- tamper rejection over the socket (send a corrupted packet to B) ---
    good = P.build_packet(kab, 999, int(time.time() * 1000), seed, 1.0)
    raw = bytearray(good.SerializeToString())
    raw[-1] ^= 0xFF                          # flip a byte (hits the HMAC field region)
    before = B.rx_bad_hmac
    r, w = await asyncio.open_connection("127.0.0.1", pb)
    await _write_frame(w, bytes(raw)); w.close()
    for _ in range(50):
        if B.rx_bad_hmac > before:
            break
        await asyncio.sleep(0.02)
    assert B.rx_bad_hmac == before + 1 and B.rx_ok == 1, (B.rx_bad_hmac, B.rx_ok)
    print("  socket tamper -> rejected (bad HMAC)  OK")

    # --- replay / out-of-order rejection (seq <= last) ---
    replay = P.build_packet(kab, 1, int(time.time() * 1000), seed, 1.0)  # seq 1 <= last
    before_r = B.rx_replay
    r, w = await asyncio.open_connection("127.0.0.1", pb)
    await _write_frame(w, replay.SerializeToString()); w.close()
    for _ in range(50):
        if B.rx_replay > before_r:
            break
        await asyncio.sleep(0.02)
    assert B.rx_replay == before_r + 1 and B.rx_ok == 1, (B.rx_replay, B.rx_ok)
    print("  socket replay (seq<=last) -> rejected  OK")

    async def send_to_b(body: bytes):
        r, w = await asyncio.open_connection("127.0.0.1", pb)
        await _write_frame(w, body); w.close()

    async def wait_for(pred):
        for _ in range(50):
            if pred():
                return
            await asyncio.sleep(0.02)

    now = int(time.time() * 1000)
    seq_hi = B._last_in_seq + 10_000_000

    # --- stale timestamp (older than the freshness window) ---
    before = B.rx_stale
    await send_to_b(P.build_packet(kab, seq_hi, now - 10 * 60_000, seed, 1.0).SerializeToString())
    await wait_for(lambda: B.rx_stale > before)
    assert B.rx_stale == before + 1 and B.rx_ok == 1, (B.rx_stale, B.rx_ok)

    # --- wrong dimension / NaN / undecodable frame ---
    before = B.rx_malformed
    short = np.random.randn(D - 8).astype(np.float32)
    nan = seed.copy(); nan[3] = np.nan
    await send_to_b(P.build_packet(kab, seq_hi + 1, now, short, 1.0).SerializeToString())
    await send_to_b(P.build_packet(kab, seq_hi + 2, now, nan, 1.0).SerializeToString())
    await send_to_b(b"\xff\xff\xff not a protobuf")
    await wait_for(lambda: B.rx_malformed >= before + 3)
    assert B.rx_malformed == before + 3 and B.rx_ok == 1, (B.rx_malformed, B.rx_ok)
    print("  socket stale timestamp / wrong dim / NaN / garbage frame -> dropped  OK")

    # --- receiver restart: replay of a recently accepted packet is still caught ---
    fresh = P.build_packet(kab, seq_hi + 3, int(time.time() * 1000), seed, 1.0)
    await send_to_b(fresh.SerializeToString())
    await wait_for(lambda: B.rx_ok >= 2)
    assert B.rx_ok == 2, B.rx_ok
    B._last_in_seq = -1                         # simulate a restarted receiver's counter
    before_r = B.rx_replay
    await send_to_b(fresh.SerializeToString())
    await wait_for(lambda: B.rx_replay > before_r)
    assert B.rx_replay == before_r + 1 and B.rx_ok == 2, (B.rx_replay, B.rx_ok)

    # --- sender restart: new sequence numbers still exceed the old high-water mark ---
    A2 = RingDaemon(_cfg("node_a", in_key=kca, out_key=kab, peer_port=pb))
    assert A2._out_seq == 0
    await A2._forward(seed, 1.0)
    assert A2._out_seq > A._out_seq, (A2._out_seq, A._out_seq)
    print("  replay after receiver restart caught; sender seq survives restart  OK")

    await A.stop(); await B.stop(); await C.stop()


def listen_host_test():
    """The listener binds to its in-link (RING_UPSTREAM_HOST), not 0.0.0.0."""
    from ring import config as rc
    saved = {k: os.environ.pop(k, None) for k in ("RING_LISTEN_HOST", "RING_UPSTREAM_HOST")}
    try:
        assert rc._listen_host() == "0.0.0.0"                  # local tests: unchanged
        os.environ["RING_UPSTREAM_HOST"] = "127.0.0.1"
        assert rc._listen_host() == "127.0.0.1"                # address facing the upstream peer
        os.environ["RING_LISTEN_HOST"] = "127.0.0.2"
        assert rc._listen_host() == "127.0.0.2"                # explicit override wins
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    print("  listen host: upstream in-link address; explicit override; 0.0.0.0 default  OK")


def main():
    np.random.seed(0)
    pure_tests()
    listen_host_test()
    asyncio.run(socket_loop_test())
    print("PHASE 3 OK: ring round-trips, HMAC enforced, replay blocked, vectors only, "
          "in-link-only listener.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
