"""
Common interface for the ring encoders (CLAUDE.md §4, §5).

Every encoder turns text into the ring's split-slice vector:

    [ semantic slice (dim - affect_dim) | affect slice (affect_dim = 7 Ekman) ]

`slices(text)` gives the two parts separately (semantic: unit length or zero;
affect: a probability distribution over EKMAN_LABELS), and `encode(text)`
concatenates them (each slice scaled to unit length, then weighted) and
L2-normalises the whole, as float32 of shape (dim,). The two slices are
concatenated, never added element-wise.

`ring_providers()` hands an encoder's slices to ring.packet.VectorTransform as
its u_t / v_e providers, so the ring can swap encoders without any change to
the ring code, its isolation or its HMAC.
"""

from typing import Callable, Dict, Sequence, Tuple

import numpy as np

RING_DIM = 512
AFFECT_DIM = 7                      # same as ring.packet.AFFECT_DIM
# j-hartmann/emotion-english-distilroberta-base label order (its id2label), so a
# real classifier can replace the lexicon without reordering the slice.
EKMAN_LABELS = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")


class EncoderError(RuntimeError):
    """An encoder could not produce a ring vector."""


class EncoderUnavailable(EncoderError):
    """The encoder's backend (e.g. the embedding server) is unreachable,
    timed out, or answered with something that is not an embedding."""


def unit(v: np.ndarray) -> np.ndarray:
    """L2-normalise; a zero vector stays zero (never NaN)."""
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0.0 else v


def assemble(sem: np.ndarray, affect: np.ndarray,
             sem_weight: float = 1.0, affect_weight: float = 1.0) -> np.ndarray:
    """Split-slice concat of unit(sem)*w_s and unit(affect)*w_a, then L2-normalised."""
    parts = [unit(sem) * np.float32(sem_weight)]
    if affect.shape[0]:
        parts.append(unit(affect) * np.float32(affect_weight))
    return unit(np.concatenate(parts).astype(np.float32))


class RingEncoder:
    """Base class. Subclasses set dim / affect_dim / id and implement slices()."""

    dim: int = RING_DIM
    affect_dim: int = AFFECT_DIM
    sem_weight: float = 1.0
    affect_weight: float = 1.0
    id: str = "abstract"

    @property
    def sem_dim(self) -> int:
        return self.dim - self.affect_dim

    def slices(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def encode(self, text: str) -> np.ndarray:
        return self.encode_tagged(text)[0]

    def encode_tagged(self, text: str) -> Tuple[np.ndarray, str]:
        """(vector, id of the encoder that actually produced it). Vectors from
        different encoders live in different spaces and must not be compared;
        an encoder with a fallback reports the fallback's id here."""
        sem, aff = self.slices(text)
        return assemble(sem, aff, self.sem_weight, self.affect_weight), self.id

    def encode_many(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self.encode(t) for t in texts]) if texts else \
            np.zeros((0, self.dim), dtype=np.float32)


def ring_providers(encoder: RingEncoder, text_source: Callable[[], str]) -> Dict[str, Callable]:
    """u_t / v_e providers for ring.packet.VectorTransform, fed from `encoder`
    on the pod's own latest text (text_source() is local; nothing textual ever
    leaves the pod, only the resulting numbers).

        VectorTransform(dim=enc.dim, affect_dim=enc.affect_dim,
                        **ring_providers(enc, lambda: latest_event))
    """
    last: Dict[str, tuple] = {}         # one-entry cache: u_t and v_e share one encode

    def _slices() -> Tuple[np.ndarray, np.ndarray]:
        text = text_source()
        if last.get("text", (None,))[0] != text:
            last["text"] = (text,)
            last["slices"] = encoder.slices(text)
        return last["slices"]

    def u_t() -> np.ndarray:
        return _slices()[0]

    def v_e() -> np.ndarray:
        return _slices()[1]

    return {"u_t": u_t, "v_e": v_e}
