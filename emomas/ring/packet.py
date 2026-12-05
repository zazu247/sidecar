"""
RingPacket codec, HMAC, and the split-slice fusion transform.

Pure functions only (no sockets) so the ring math is unit-testable. The wire
type is the compiled protobuf `RingPacket` (see ring.proto). By construction it
carries NO raw text, NO peer IDs, NO objective IDs — only the six numeric/bytes
fields. `assert_vector_only()` enforces that invariant.

Vector layout (split-slice, CLAUDE.md §5): a length-D fp16 vector whose last
AFFECT_DIM entries are the affect (Ekman) slice and whose first D-AFFECT_DIM
entries are the semantic slice. The two encoders are concatenated, never summed
element-wise.
"""

import hmac
import hashlib
import struct
from typing import Callable, Optional, Tuple

import numpy as np

from . import ring_pb2

AFFECT_DIM = 7                      # j-hartmann Ekman classes
_LN_EPS = 1e-5

# The only fields the wire type is allowed to carry.
_ALLOWED_FIELDS = {
    "sequence_num", "timestamp_unix_ms", "vector_dim",
    "z_out_fp16", "delta_norm", "hmac_sha256",
}


# ---------------- fp16 vector codec ----------------
def vec_to_fp16_bytes(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float16).tobytes()


def fp16_bytes_to_vec(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float16).astype(np.float32)


# ---------------- HMAC over a canonical byte image ----------------
def signing_bytes(seq: int, ts_ms: int, dim: int, delta: float, z_bytes: bytes) -> bytes:
    """Deterministic image of the signed fields (independent of protobuf
    serialization order). float delta is packed as float32 for stability."""
    head = struct.pack(">QqIf", seq, ts_ms, dim, float(delta))
    return head + z_bytes


def sign(key: bytes, seq: int, ts_ms: int, dim: int, delta: float, z_bytes: bytes) -> bytes:
    return hmac.new(key, signing_bytes(seq, ts_ms, dim, delta, z_bytes), hashlib.sha256).digest()


def verify(key: bytes, pkt: "ring_pb2.RingPacket") -> bool:
    expected = sign(key, pkt.sequence_num, pkt.timestamp_unix_ms,
                    pkt.vector_dim, pkt.delta_norm, pkt.z_out_fp16)
    return hmac.compare_digest(expected, pkt.hmac_sha256)  # constant-time


def assert_vector_only(pkt: "ring_pb2.RingPacket") -> None:
    """Fail loudly if the wire type ever grows a text/ID field."""
    present = {f.name for f, _ in pkt.ListFields()}
    extra = present - _ALLOWED_FIELDS
    if extra:
        raise ValueError(f"RingPacket carries disallowed fields: {sorted(extra)}")


def build_packet(key: bytes, seq: int, ts_ms: int, z_out: np.ndarray, delta: float) -> "ring_pb2.RingPacket":
    z_bytes = vec_to_fp16_bytes(z_out)
    dim = z_out.shape[0]
    pkt = ring_pb2.RingPacket(
        sequence_num=seq, timestamp_unix_ms=ts_ms, vector_dim=dim,
        z_out_fp16=z_bytes, delta_norm=float(delta),
        hmac_sha256=sign(key, seq, ts_ms, dim, delta, z_bytes),
    )
    assert_vector_only(pkt)
    return pkt


# ---------------- split-slice fusion ----------------
def layernorm(x: np.ndarray) -> np.ndarray:
    mu = x.mean()
    sd = x.std()
    return (x - mu) / (sd + _LN_EPS)


Provider = Callable[[], np.ndarray]


class VectorTransform:
    """z_out = concat( LayerNorm(alpha*f(z_in_sem) + beta*p_i + gamma*u_t),
                       lambda_e * v_e )

    p_i (character), u_t (local context) and v_e (affect, len AFFECT_DIM) are
    injected via providers so Phase 4/5 can supply the real encoder outputs;
    defaults keep the ring deterministic for plumbing tests.
    """

    def __init__(self, dim: int, affect_dim: int = AFFECT_DIM,
                 alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0,
                 lambda_e: float = 1.0,
                 f: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 p_i: Optional[Provider] = None,
                 u_t: Optional[Provider] = None,
                 v_e: Optional[Provider] = None):
        self.dim = dim
        self.affect_dim = affect_dim
        self.sem_dim = dim - affect_dim
        self.alpha, self.beta, self.gamma, self.lambda_e = alpha, beta, gamma, lambda_e
        self.f = f or (lambda z: z)
        self.p_i = p_i or (lambda: np.zeros(self.sem_dim, dtype=np.float32))
        self.u_t = u_t or (lambda: np.zeros(self.sem_dim, dtype=np.float32))
        self.v_e = v_e or (lambda: np.full(self.affect_dim, 1.0 / self.affect_dim, dtype=np.float32))

    def __call__(self, z_in: np.ndarray) -> Tuple[np.ndarray, float]:
        z_in = np.asarray(z_in, dtype=np.float32)
        sem_in = z_in[:self.sem_dim]
        sem = layernorm(self.alpha * self.f(sem_in)
                        + self.beta * self.p_i()
                        + self.gamma * self.u_t())
        aff = self.lambda_e * self.v_e()
        z_out = np.concatenate([sem, aff]).astype(np.float16).astype(np.float32)
        delta = float(np.linalg.norm(z_out - z_in))
        return z_out, delta
