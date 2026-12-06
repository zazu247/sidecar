"""
Deterministic affect encoder: no model, standard library + numpy only.

  affect slice (7):    a lexicon read of the text over EKMAN_LABELS, as a
                       probability distribution. Neutral holds a prior mass of
                       1.0, so text with no emotion words reads as neutral.
                       Negators ("not", "never", "n't", ...) within 3 tokens
                       damp a hit to 0.25; intensifiers ("very", "so", ...)
                       boost the next hit x1.5; "!" boosts every emotional
                       hit by up to x1.6.
  semantic slice (505): signed feature hashing of unigrams and bigrams
                       (blake2b, so identical across processes and machines;
                       Python's hash() is salted per process), L2-normalised.

It stands in for j-hartmann/emotion-english-distilroberta-base (CLAUDE.md Â§4)
and keeps that model's label order, so the real classifier can replace
ekman() later. Same input, same vector, always.
"""

import hashlib
import re
from typing import Dict, Tuple

import numpy as np

from .base import AFFECT_DIM, EKMAN_LABELS, RING_DIM, RingEncoder, unit

# Word -> Ekman class. Entries ending in "*" match as prefixes.
LEXICON: Dict[str, Tuple[str, ...]] = {
    "anger": ("angr*", "anger*", "furious", "fury", "rage*", "mad", "outrag*", "irritat*",
              "annoy*", "hostil*", "hate*", "hatred", "resent*", "livid", "infuriat*",
              "frustrat*", "unfair", "insult*", "threat*", "unacceptable"),
    "disgust": ("disgust*", "gross", "revolt*", "repuls*", "sicken*", "vile", "nasty",
                "appall*", "despicable", "contempt*", "loathe*", "abhor*", "shameful",
                "sleaz*", "slimy", "yuck"),
    "fear": ("afraid", "fear*", "scare*", "scary", "terrif*", "panic*", "anxious", "anxiety",
             "worr*", "nervous", "dread*", "frighten*", "alarm*", "threaten*", "risk*",
             "uneasy", "desperate", "helpless", "overwhelm*", "unsafe", "danger*"),
    "joy": ("happy", "happi*", "glad", "joy*", "delight*", "pleased", "pleasure", "pleasant", "great", "wonderful",
            "excellent", "thank*", "grateful", "relief", "relieved", "love*", "lovely", "good", "fantastic",
            "excit*", "cheer*", "hope", "hoping", "hopeful*", "agree*", "perfect", "appreciat*"),
    "sadness": ("sad", "sadly", "sadness", "unhappy", "depress*", "miser*", "grief", "griev*",
                "sorrow*", "heartbr*", "lonely", "hopeless", "disappoint*", "regret*", "cry", "cried", "crying",
                "tears", "loss", "lost", "sorry", "struggl*", "hardship", "suffer*", "broke"),
    "surprise": ("surpris*", "astonish*", "amaz*", "shock*", "stunn*", "unexpected*",
                 "sudden*", "wow", "whoa", "incredibl*", "unbeliev*", "startl*"),
}
NEGATORS = frozenset({"not", "no", "never", "none", "nobody", "nothing", "neither", "nor",
                      "without", "hardly", "barely", "cannot", "cant", "dont", "isnt",
                      "wasnt", "arent", "wont", "didnt", "doesnt"})
INTENSIFIERS = frozenset({"very", "really", "so", "extremely", "totally", "absolutely",
                          "incredibly", "deeply", "truly", "completely", "utterly", "too"})
NEGATION_WINDOW = 3
NEGATED_WEIGHT = 0.25
INTENSIFIER_GAIN = 1.5
NEUTRAL_PRIOR = 1.0

_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")
_LABEL_INDEX = {lab: i for i, lab in enumerate(EKMAN_LABELS)}


def _build_index():
    exact, prefixes = {}, []
    for label, words in LEXICON.items():
        for w in words:
            if w.endswith("*"):
                prefixes.append((w[:-1], label))
            else:
                exact[w] = label
    prefixes.sort(key=lambda p: -len(p[0]))         # longest stem wins
    return exact, tuple(prefixes)


_EXACT, _PREFIXES = _build_index()


def _label_of(tok: str):
    if tok in _EXACT:
        return _EXACT[tok]
    for stem, label in _PREFIXES:
        if tok.startswith(stem):
            return label
    return None


def tokens(text: str):
    return _TOKEN.findall((text or "").lower())


def ekman(text: str) -> np.ndarray:
    """Probability distribution (float32, len 7) over EKMAN_LABELS."""
    scores = np.zeros(len(EKMAN_LABELS), dtype=np.float64)
    scores[_LABEL_INDEX["neutral"]] = NEUTRAL_PRIOR
    bang = 1.0 + 0.2 * min((text or "").count("!"), 3)
    since_neg = NEGATION_WINDOW + 1
    gain = 1.0
    for tok in tokens(text):
        bare = tok.replace("'", "")
        if bare in NEGATORS or tok.endswith("n't"):
            since_neg = 0
            continue
        if bare in INTENSIFIERS:
            gain = INTENSIFIER_GAIN
            continue
        since_neg += 1
        label = _label_of(bare)
        if label is not None:
            w = gain * bang * (NEGATED_WEIGHT if since_neg <= NEGATION_WINDOW else 1.0)
            scores[_LABEL_INDEX[label]] += w
        gain = 1.0
    return (scores / scores.sum()).astype(np.float32)


def _bucket(feature: str, dim: int) -> Tuple[int, float]:
    h = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    n = int.from_bytes(h, "big")
    return n % dim, (1.0 if (n >> 63) & 1 else -1.0)


def hashed_features(text: str, dim: int) -> np.ndarray:
    """Signed unigram+bigram feature hashing, L2-normalised (zero for empty text)."""
    v = np.zeros(dim, dtype=np.float32)
    toks = [t.replace("'", "") for t in tokens(text)]
    feats = [f"u:{t}" for t in toks] + [f"b:{a}_{b}" for a, b in zip(toks, toks[1:])]
    for f in feats:
        i, s = _bucket(f, dim)
        v[i] += s
    return unit(v)


class AffectEncoder(RingEncoder):
    """Lexicon affect slice + hashed lexical semantic slice. Deterministic."""

    def __init__(self, dim: int = RING_DIM, affect_dim: int = AFFECT_DIM,
                 sem_weight: float = 1.0, affect_weight: float = 1.0):
        if affect_dim not in (0, AFFECT_DIM):
            raise ValueError(f"affect_dim must be 0 or {AFFECT_DIM}, got {affect_dim}")
        if dim <= affect_dim:
            raise ValueError(f"dim {dim} must exceed affect_dim {affect_dim}")
        self.dim, self.affect_dim = dim, affect_dim
        self.sem_weight, self.affect_weight = sem_weight, affect_weight
        self.id = f"affect-lexicon:v1:{dim}:{affect_dim}"

    def ekman(self, text: str) -> np.ndarray:
        return ekman(text)

    def slices(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        aff = ekman(text) if self.affect_dim else np.zeros(0, dtype=np.float32)
        return hashed_features(text, self.sem_dim), aff
