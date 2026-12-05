"""Vector-ring package: compiled proto, codec/HMAC/fusion, and the daemon."""
from .packet import (
    AFFECT_DIM, VectorTransform, build_packet, verify, sign,
    vec_to_fp16_bytes, fp16_bytes_to_vec, assert_vector_only, layernorm,
)
from .config import RingConfig
from .daemon import RingDaemon

__all__ = [
    "AFFECT_DIM", "VectorTransform", "build_packet", "verify", "sign",
    "vec_to_fp16_bytes", "fp16_bytes_to_vec", "assert_vector_only", "layernorm",
    "RingConfig", "RingDaemon",
]
