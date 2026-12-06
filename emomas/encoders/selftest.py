"""
Ring encoder verification. Run from emomas/:  python encoders/selftest.py
(also works from the repo root:                python emomas/encoders/selftest.py)

Offline: a mock llama-server (stdlib http.server) stands in for Qwen3-Embedding.
  1. AffectEncoder: shape (512,), float32, unit norm, deterministic (also across
     processes), Ekman slice reads anger / joy / fear / neutral, negation damps
  2. ring seam: ring_providers() feeds VectorTransform; packets still sign and
     verify with the unchanged HMAC code; affect slice = the Ekman read
  3. Qwen3Encoder vs mock: POST /v1/embeddings, Matryoshka truncation (1024 ->
     505, re-normalised), zero-pad when the model returns fewer dims,
     affect_dim=0 -> all 512 from Qwen3, base URL from env / without /v1,
     batch = one call, llamacpp cache rule honoured
  4. failures: refused port, timeout, malformed reply -> EncoderUnavailable;
     a fallback is used only when given, loudly, and tagged with its own id

  --live   one short smoke call to the real server (QWEN3_EMBED_URL, default
           http://127.0.0.1:8081/v1) if its /health answers; skipped otherwise.
"""

import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_EMOMAS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ROOT = os.path.dirname(_EMOMAS)
sys.path[:0] = [_EMOMAS, _ROOT]

import numpy as np  # noqa: E402

from encoders import (AFFECT_DIM, EKMAN_LABELS, RING_DIM, AffectEncoder,  # noqa: E402
                      EncoderUnavailable, ekman, ring_providers)
from encoders.affect import hashed_features  # noqa: E402
from encoders.qwen3 import Qwen3Encoder, fit_dim  # noqa: E402
try:  # ring_pb2 needs protobuf >= 7.35.1 (Python >= 3.10, the pod image); the host venv may lack it
    from ring import packet as P  # noqa: E402
    _RING_ERR = None
except Exception as _e:  # noqa: BLE001  (protobuf VersionError, ImportError)
    P, _RING_ERR = None, f"{type(_e).__name__}: {str(_e)[:120]}"


def _packet_math_only():
    """ring/packet.py with a stub ring_pb2, for hosts whose protobuf is too old:
    exercises VectorTransform (pure numpy) but not the wire packet / HMAC."""
    import importlib.util
    import types
    for k in [k for k in sys.modules if k == "ring" or k.startswith("ring.")]:
        del sys.modules[k]
    pkg = types.ModuleType("ring")
    pkg.__path__ = [os.path.join(_EMOMAS, "ring")]
    sys.modules["ring"] = pkg
    sys.modules["ring.ring_pb2"] = types.ModuleType("ring.ring_pb2")
    spec = importlib.util.spec_from_file_location("ring.packet", os.path.join(_EMOMAS, "ring", "packet.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ring.packet"] = mod
    spec.loader.exec_module(mod)
    for k in ("ring", "ring.ring_pb2", "ring.packet"):   # leave no stub behind
        sys.modules.pop(k, None)
    return mod

PASSED = []
SEM = RING_DIM - AFFECT_DIM


def ok(name):
    PASSED.append(name)
    print(f"PASS  {name}")


def _top(text):
    return EKMAN_LABELS[int(np.argmax(ekman(text)))]


# ---------------------------------------------------------------- mock server
class _QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass                                # client gave up (timeout test): expected


class MockEmbed:
    """/v1/embeddings returning `native` dims (deterministic per text)."""

    def __init__(self, native=1024, delay=0.0, malformed=False, n_slots=1):
        self.native, self.delay, self.malformed = native, delay, malformed
        self.log = []
        self.tokens = {i: 0 for i in range(n_slots)}
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                mock.log.append(("GET", self.path, None))
                if self.path == "/slots":
                    return self._send(200, [{"id": i} for i in mock.tokens])
                if self.path == "/health":
                    return self._send(200, {"status": "ok"})
                self._send(404, {})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                mock.log.append(("POST", self.path, body))
                m = re.match(r"/slots/(\d+)\?action=erase", self.path)
                if m:
                    sid = int(m.group(1))
                    erased, mock.tokens[sid] = mock.tokens[sid], 0
                    return self._send(200, {"id_slot": sid, "n_erased": erased})
                if self.path == "/v1/embeddings":
                    if mock.delay:
                        time.sleep(mock.delay)
                    if mock.malformed:
                        return self._send(200, {"oops": True})
                    mock.tokens[0] += 10
                    data = [{"index": i, "embedding": (hashed_features(t, mock.native) * 3.0).tolist()}
                            for i, t in enumerate(body["input"])]
                    return self._send(200, {"data": data})
                self._send(404, {})

        self.srv = _QuietServer(("127.0.0.1", 0), H)
        self.root = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.url = self.root + "/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def embed_posts(self):
        return [b for m, p, b in self.log if p == "/v1/embeddings"]

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def _closed_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# ---------------------------------------------------------------- 1. affect
def test_affect_encoder():
    enc = AffectEncoder()
    texts = ["I am furious, this is outrageous and unfair!",
             "Thank you, that is wonderful, I'm so happy we agree.",
             "I'm scared and worried I will lose the house.",
             "The payment is due on the fifth.", ""]
    for t in texts:
        v = enc.encode(t)
        assert v.shape == (RING_DIM,) and v.dtype == np.float32, (v.shape, v.dtype)
        assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5, np.linalg.norm(v)
        assert np.isfinite(v).all()
        assert np.array_equal(v, enc.encode(t)), "not deterministic"
    assert enc.encode_many(texts).shape == (len(texts), RING_DIM)
    ok("affect: shape 512, float32, unit norm, deterministic, finite (incl. empty text)")

    assert _top(texts[0]) == "anger", ekman(texts[0])
    assert _top(texts[1]) == "joy", ekman(texts[1])
    assert _top(texts[2]) == "fear", ekman(texts[2])
    assert _top(texts[3]) == "neutral", ekman(texts[3])
    assert np.allclose(ekman(""), np.eye(7)[EKMAN_LABELS.index("neutral")])
    for t in texts:
        assert abs(float(ekman(t).sum()) - 1.0) < 1e-5
    j = EKMAN_LABELS.index("joy")
    assert ekman("I am not happy")[j] < ekman("I am happy")[j] < ekman("I am very happy")[j]
    assert ekman("I don't love this")[j] < ekman("I love this")[j]
    ok("affect: Ekman read (anger/joy/fear/neutral), sums to 1, negation damps, intensifier boosts")

    v = enc.encode(texts[0])
    aff = v[SEM:]
    e = ekman(texts[0])
    assert np.allclose(aff / np.linalg.norm(aff), e / np.linalg.norm(e), atol=1e-6)
    a, b, c = (enc.encode(t) for t in ("pay the debt in march", "pay the debt in april",
                                       "the weather is sunny at the beach"))
    assert float(a @ b) > float(a @ c), "lexical slice should rank the near paraphrase higher"
    assert AffectEncoder(affect_dim=0).encode("x").shape == (RING_DIM,)
    ok("affect: last 7 dims = Ekman slice; lexical semantic slice ranks overlap; affect_dim=0 ok")

    code = ("import sys; sys.path.insert(0, sys.argv[1]); from encoders import AffectEncoder;"
            "import hashlib; print(hashlib.sha256(AffectEncoder().encode(sys.argv[2]).tobytes()).hexdigest())")
    here = __import__("hashlib").sha256(enc.encode(texts[1]).tobytes()).hexdigest()
    outs = {subprocess.run([sys.executable, "-c", code, _EMOMAS, texts[1]], capture_output=True,
                           text=True, check=True).stdout.strip() for _ in range(2)}
    assert outs == {here}, (outs, here)
    ok("affect: identical vector across processes (no salted hash)")


# ---------------------------------------------------------------- 2. ring seam
def test_ring_seam():
    mod = P if P is not None else _packet_math_only()
    enc = AffectEncoder()
    latest = {"text": "I'm worried, the deadline is terrifying."}
    calls = {"n": 0}
    real = enc.slices

    def counting(t):
        calls["n"] += 1
        return real(t)
    enc.slices = counting
    tr = mod.VectorTransform(dim=RING_DIM, affect_dim=AFFECT_DIM,
                             **ring_providers(enc, lambda: latest["text"]))
    z_in = AffectEncoder().encode("opening offer: ninety days")
    z_out, delta = tr(z_in)
    assert z_out.shape == (RING_DIM,) and np.isfinite(z_out).all() and delta > 0
    assert calls["n"] == 1, "u_t and v_e should share one encode"
    assert np.allclose(z_out[SEM:], ekman(latest["text"]), atol=2e-3)
    latest["text"] = "Wonderful, thank you!"
    z2, _ = tr(z_in)
    assert calls["n"] == 2 and not np.allclose(z2[SEM:], z_out[SEM:])
    ok("ring seam: providers feed VectorTransform (u_t = semantic slice, v_e = Ekman), one encode per step")
    if P is None:
        print(f"SKIP  ring seam packet/HMAC: ring_pb2 not importable here ({_RING_ERR})")
        return
    key = os.urandom(32)
    pkt = P.build_packet(key, 1, int(time.time() * 1000), z_out, delta)
    assert P.verify(key, pkt) and not P.verify(os.urandom(32), pkt)
    P.assert_vector_only(pkt)
    ok("ring seam: encoder-fed packet signs and verifies with the unchanged HMAC; vector-only")


# ---------------------------------------------------------------- 3. qwen3
def test_qwen3_mock():
    mock = MockEmbed(native=1024)
    try:
        enc = Qwen3Encoder(base_url=mock.url, kind="vllm")
        t = "Could we split the remaining balance over six months?"
        v = enc.encode(t)
        assert v.shape == (RING_DIM,) and v.dtype == np.float32
        assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5
        assert enc.native_dim == 1024
        full = hashed_features(t, 1024)
        sem = v[:SEM] / np.linalg.norm(v[:SEM])
        assert np.allclose(sem, full[:SEM] / np.linalg.norm(full[:SEM]), atol=1e-6)
        e = ekman(t)
        assert np.allclose(v[SEM:] / np.linalg.norm(v[SEM:]), e / np.linalg.norm(e), atol=1e-6)
        assert np.array_equal(v, enc.encode(t))
        post = mock.embed_posts()[0]
        assert post["model"] == "qwen3-embedding-0.6b" and post["input"] == [t]
        assert "cache_prompt" not in post, "vLLM path must not send llama.cpp fields"
        ok("qwen3: POST /v1/embeddings, 1024 -> first 505 dims re-normalised + 7 Ekman, unit 512")

        n0 = len(mock.embed_posts())
        m = enc.encode_many(["a b", "c d", "e f"])
        assert m.shape == (3, RING_DIM) and len(mock.embed_posts()) == n0 + 1
        assert np.allclose(m[1], enc.encode("c d"))
        full512 = Qwen3Encoder(base_url=mock.root, affect_dim=0, kind="vllm").encode(t)
        assert np.allclose(full512, full[:RING_DIM] / np.linalg.norm(full[:RING_DIM]), atol=1e-6)
        ok("qwen3: batch is one call; base URL without /v1 works; affect_dim=0 -> first 512 dims")
    finally:
        mock.close()

    small = MockEmbed(native=300)
    try:
        os.environ["QWEN3_EMBED_URL"] = small.url
        enc = Qwen3Encoder(kind="vllm")
        assert enc.base_url == small.url
        v = enc.encode("short model output")
        assert enc.native_dim == 300 and v.shape == (RING_DIM,)
        assert np.all(v[300:SEM] == 0.0), "padding must be zeros"
        assert np.allclose(fit_dim(np.ones(3), 5), np.array([1, 1, 1, 0, 0]) / np.sqrt(3))
        ok("qwen3: fewer native dims -> zero-padded (cosines preserved); QWEN3_EMBED_URL honoured")
    finally:
        os.environ.pop("QWEN3_EMBED_URL", None)
        small.close()

    lc = MockEmbed(native=1024, n_slots=2)
    try:
        enc = Qwen3Encoder(base_url=lc.url, kind="llamacpp")
        enc.encode("cache rule")
        post = lc.embed_posts()[0]
        assert post["cache_prompt"] is False
        erases = [p for m, p, _ in lc.log if "action=erase" in p]
        assert sorted(erases) == sorted(["/slots/0?action=erase"] * 2 + ["/slots/1?action=erase"] * 2)
        assert all(v == 0 for v in lc.tokens.values())
        ok("qwen3: llamacpp -> cache_prompt=false, every slot erased + verified after the call")
    finally:
        lc.close()


# ---------------------------------------------------------------- 4. failures
def test_qwen3_failures():
    dead = f"http://127.0.0.1:{_closed_port()}/v1"
    for kind in ("vllm", "llamacpp"):
        enc = Qwen3Encoder(base_url=dead, kind=kind, timeout=2.0)
        try:
            enc.encode("hello")
            raise AssertionError("expected EncoderUnavailable")
        except EncoderUnavailable:
            pass
    ok("qwen3: refused port -> EncoderUnavailable (vllm and llamacpp paths)")

    slow = MockEmbed(delay=1.5)
    try:
        t0 = time.time()
        try:
            Qwen3Encoder(base_url=slow.url, kind="vllm", timeout=0.3).encode("hi")
            raise AssertionError("expected timeout")
        except EncoderUnavailable:
            pass
        assert time.time() - t0 < 1.4, "timeout not applied"
    finally:
        slow.close()
    bad = MockEmbed(malformed=True)
    try:
        try:
            Qwen3Encoder(base_url=bad.url, kind="vllm").encode("hi")
            raise AssertionError("expected EncoderUnavailable on malformed reply")
        except EncoderUnavailable:
            pass
    finally:
        bad.close()
    ok("qwen3: timeout and malformed reply -> EncoderUnavailable")

    fb = AffectEncoder()
    enc = Qwen3Encoder(base_url=dead, kind="vllm", timeout=2.0, fallback=fb)
    v, tag = enc.encode_tagged("I'm worried")
    assert tag == fb.id and np.array_equal(v, fb.encode("I'm worried")) and enc.fallbacks == 1
    assert enc.encode_many(["a", "b"]).shape == (2, RING_DIM) and enc.fallbacks == 2
    try:
        enc.slices("x")
        raise AssertionError("slices() must never mix encoders")
    except EncoderUnavailable:
        pass
    try:
        Qwen3Encoder(base_url=dead, fallback=AffectEncoder(dim=256))
        raise AssertionError("mismatched fallback accepted")
    except ValueError:
        pass
    ok("qwen3: fallback only when given, loud, tagged with the fallback's id; slices never mix")


# ---------------------------------------------------------------- live (opt-in)
def live_smoke():
    url = (os.environ.get("QWEN3_EMBED_URL") or "http://127.0.0.1:8081/v1").rstrip("/")
    root = url[:-3] if url.endswith("/v1") else url
    try:
        with urllib.request.urlopen(root + "/health", timeout=3) as r:
            health = json.loads(r.read() or b"{}")
    except Exception as e:
        print(f"SKIP  live: {root}/health unreachable ({type(e).__name__})")
        return
    if health.get("status") not in (None, "ok"):
        print(f"SKIP  live: server not idle ({health})")
        return
    enc = Qwen3Encoder(base_url=url)
    v = enc.encode("Could we split the remaining balance over six months?")
    assert v.shape == (RING_DIM,) and abs(float(np.linalg.norm(v)) - 1.0) < 1e-4
    print(f"LIVE  {url}: model returned {enc.native_dim} dims -> ring vector {v.shape[0]}")


def main():
    test_affect_encoder()
    test_ring_seam()
    test_qwen3_mock()
    test_qwen3_failures()
    print(f"\nencoders selftest: {len(PASSED)} checks passed")
    if "--live" in sys.argv:
        live_smoke()


if __name__ == "__main__":
    main()
