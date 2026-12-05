"""Env-driven ring configuration for a pod."""

import os
from dataclasses import dataclass
from typing import Optional

from .packet import AFFECT_DIM


def _load_key(path: Optional[str]) -> bytes:
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"ring HMAC key file not found: {path!r}")
    txt = open(path, "r", encoding="utf-8").read().strip()
    try:
        return bytes.fromhex(txt)              # gen-ring-secrets.sh writes hex
    except ValueError:
        return txt.encode("utf-8")             # tolerate a raw-bytes key file


@dataclass
class RingConfig:
    node_id: str
    listen_host: str
    listen_port: int
    peer_host: str
    peer_port: int
    in_key: bytes
    out_key: bytes
    dim: int
    affect_dim: int
    epsilon: float
    alpha: float
    beta: float
    gamma: float
    lambda_e: float
    max_forwards: int        # 0 = unlimited (delta-gating is the natural stop)
    # Packets whose signed timestamp is further than this from local time are
    # dropped; bounds replay after a receiver restart to this window.
    max_skew_ms: int = 30_000

    @classmethod
    def from_env(cls) -> "RingConfig":
        return cls(
            node_id=os.environ.get("NODE_ID", "node_?"),
            listen_host=os.environ.get("RING_LISTEN_HOST", "0.0.0.0"),
            listen_port=int(os.environ.get("RING_LISTEN_PORT", "9100")),
            peer_host=os.environ.get("RING_PEER_HOST", ""),
            peer_port=int(os.environ.get("RING_PEER_PORT", "9100")),
            in_key=_load_key(os.environ.get("RING_HMAC_IN_FILE")),
            out_key=_load_key(os.environ.get("RING_HMAC_OUT_FILE")),
            dim=int(os.environ.get("RING_VECTOR_DIM", "512")),
            affect_dim=int(os.environ.get("RING_AFFECT_DIM", str(AFFECT_DIM))),
            epsilon=float(os.environ.get("RING_EPSILON", "0.001")),
            alpha=float(os.environ.get("RING_ALPHA", "1.0")),
            beta=float(os.environ.get("RING_BETA", "1.0")),
            gamma=float(os.environ.get("RING_GAMMA", "1.0")),
            lambda_e=float(os.environ.get("RING_LAMBDA_E", "1.0")),
            max_forwards=int(os.environ.get("RING_MAX_FORWARDS", "0")),
            max_skew_ms=int(os.environ.get("RING_MAX_SKEW_MS", "30000")),
        )
