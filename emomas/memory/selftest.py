"""
LightMem per-pod memory verification. Run from emomas/:  python memory/selftest.py
(also works from the repo root:                         python emomas/memory/selftest.py)

No models, no server, injectable clock. Checks:
  1. decay: strength halves every half_life; half_life=None never decays;
     a turn-counter clock gives turn decay
  2. recall: cosine * strength ranking, top-k, a faded exact match loses to a
     fresh close match; reinforcement raises strength, resets the stamp, caps
  3. pruning below the threshold (and prune_below=0 keeps faded entries)
  4. capacity: the weakest (then oldest) entry is evicted
  5. consolidation and merge_on_add fold near-duplicates (> 0.95), keep distinct
  6. spaces: vectors from different encoders are never compared
  7. pod isolation: two pods share nothing (entries, copies in/out, class state),
     a saved store reloads for its owner and is refused for any other
  8. with the AffectEncoder: remember/recall by text
"""

import os
import shutil
import sys
import tempfile

_EMOMAS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _EMOMAS)

import numpy as np  # noqa: E402

from memory import MemoryOwnershipError, PodMemory  # noqa: E402

PASSED = []
DIM = 512


def ok(name):
    PASSED.append(name)
    print(f"PASS  {name}")


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def vec(seed, dim=DIM):
    v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def near(v, eps, seed=99):
    w = v + eps * vec(seed, v.shape[0])
    return (w / np.linalg.norm(w)).astype(np.float32)


def test_decay():
    clk = Clock()
    m = PodMemory("node_a", half_life=100.0, prune_below=0.0, clock=clk)
    eid = m.add(vec(1), "x")
    e = m._entries[eid]
    assert abs(m.strength_of(e) - 1.0) < 1e-9
    clk.t += 100
    assert abs(m.strength_of(e) - 0.5) < 1e-9
    clk.t += 200
    assert abs(m.strength_of(e) - 0.125) < 1e-9
    n = PodMemory("node_a", half_life=None, prune_below=0.0, clock=clk)
    n.add(vec(1))
    clk.t += 1e9
    assert n.strength_of(next(iter(n._entries.values()))) == 1.0
    turns = {"n": 0}
    t = PodMemory("node_a", half_life=2, prune_below=0.0, clock=lambda: turns["n"])
    tid = t.add(vec(2))
    turns["n"] = 4
    assert abs(t.strength_of(t._entries[tid]) - 0.25) < 1e-9
    ok("decay: exponential half-life on the injected clock; None = no decay; turn clock works")


def test_recall_and_reinforce():
    clk = Clock()
    m = PodMemory("node_a", half_life=100.0, prune_below=0.0, reinforce=0.5,
                  max_strength=2.0, clock=clk)
    target = vec(10)
    old = m.add(target, "old exact")
    clk.t += 400                                    # old fades to 1/16
    fresh = m.add(near(target, 0.3), "fresh close")
    m.add(vec(11), "unrelated")
    hits = m.recall(target, k=2, reinforce=False)
    assert [h.text for h in hits] == ["fresh close", "old exact"], [h.text for h in hits]
    assert hits[1].cosine > hits[0].cosine and hits[0].score > hits[1].score
    assert abs(hits[1].strength - 1 / 16) < 1e-6
    assert len(m.recall(target, k=1, reinforce=False)) == 1
    ok("recall: cosine * current strength, top-k; a faded exact match ranks below a fresh close one")

    s_before = m.strength_of(m._entries[old])
    m.recall(target, k=2)
    e = m._entries[old]
    assert abs(e.strength - (s_before + 0.5)) < 1e-6 and e.stamp == clk.t and e.hits == 1
    for _ in range(10):
        m.recall(target, k=1)
    assert m._entries[fresh].strength <= 2.0 + 1e-9
    ok("reinforce: recalled entries gain strength, restamp, count hits; capped at max_strength")


def test_prune():
    clk = Clock()
    m = PodMemory("node_a", half_life=10.0, prune_below=0.1, clock=clk)
    a = m.add(vec(1), "a")
    clk.t += 20                                     # a -> 0.25
    b = m.add(vec(2), "b")
    clk.t += 20                                     # a -> 0.0625 (< 0.1), b -> 0.25
    assert m.prune() == 1 and a not in m._entries and b in m._entries
    clk.t += 1000
    assert m.recall(vec(2)) == [] and len(m) == 0, "recall must prune first"
    keep = PodMemory("node_a", half_life=10.0, prune_below=0.0, clock=clk)
    keep.add(vec(3))
    clk.t += 10_000
    assert keep.prune() == 0 and len(keep) == 1
    ok("prune: entries below the threshold dropped (also before recall); prune_below=0 keeps them")


def test_capacity():
    clk = Clock()
    m = PodMemory("node_a", half_life=100.0, prune_below=0.0, capacity=3, clock=clk)
    ids = [m.add(vec(i), f"m{i}") for i in range(3)]
    clk.t += 1
    m.recall(vec(0), k=1)                           # m0 reinforced
    m.add(vec(10), "weak", strength=0.2)            # weakest -> evicted at once
    assert len(m) == 3 and "weak" not in [e.text for e in m.entries()]
    clk.t += 1
    m.add(vec(11), "new")                           # m1 is now weakest-oldest
    texts = sorted(e.text for e in m.entries())
    assert texts == ["m0", "m2", "new"], texts
    assert m.evicted == 2 and ids[1] not in m._entries
    ok("capacity: over the cap, the lowest-strength (then oldest) entry is evicted")


def test_consolidate():
    clk = Clock()
    m = PodMemory("node_a", half_life=100.0, prune_below=0.0, clock=clk)
    base = vec(5)
    a = m.add(base, "strong", strength=2.0)
    b = m.add(near(base, 0.05), "dup")
    c = m.add(vec(6), "distinct")
    assert float(m._entries[a].vector @ m._entries[b].vector) > 0.95
    assert m.consolidate() == 1 and len(m) == 2
    e = m._entries[a]
    assert e.text == "strong" and abs(e.strength - 3.0) < 1e-6 and e.meta["merged_ids"] == [b]
    assert abs(float(np.linalg.norm(e.vector)) - 1.0) < 1e-5 and c in m._entries
    assert m.consolidate() == 0
    g = PodMemory("node_a", half_life=100.0, prune_below=0.0, merge_on_add=True, clock=clk)
    g1 = g.add(base, "first")
    assert g.add(near(base, 0.05), "again") == g1 and len(g) == 1
    assert g.add(vec(6), "other") != g1 and len(g) == 2
    ok("consolidate: near-duplicates (cos > 0.95) merged, strength summed, ids kept; merge_on_add")


def test_spaces():
    m = PodMemory("node_a", prune_below=0.0)
    v = vec(7)
    m.add(v, "qwen", space="qwen3:x")
    m.add(v, "affect", space="affect-lexicon:v1")
    assert [h.text for h in m.recall(v, space="qwen3:x", reinforce=False)] == ["qwen"]
    assert m.recall(v, reinforce=False) == []       # raw space holds nothing
    assert m.recall(vec(7, 256), space="qwen3:x", reinforce=False) == []   # dim mismatch skipped
    ok("spaces: entries from different encoders / dims are never compared")


def test_pod_isolation():
    d = tempfile.mkdtemp(prefix="lightmem_")
    try:
        clk = Clock()
        a = PodMemory("node_a", clock=clk, prune_below=0.0)
        b = PodMemory("node_b", clock=clk, prune_below=0.0)
        src = vec(1)
        meta = {"tags": ["x"]}
        a.add(src, "secret of A", meta)
        src[:] = 0.0                                # caller mutates its own buffers
        meta["tags"].append("leak")
        assert len(b) == 0 and b.recall(vec(1)) == []
        assert a._entries is not b._entries
        h = a.recall(vec(1), k=1)[0]
        assert h.text == "secret of A" and h.cosine > 0.999 and h.meta == {"tags": ["x"]}
        h.vector[:] = 0.0
        h.meta["tags"].append("leak")
        h2 = a.recall(vec(1), k=1, reinforce=False)[0]
        assert h2.cosine > 0.999 and h2.meta == {"tags": ["x"]}
        b.add(vec(2), "B only")
        assert [x.text for x in a.recall(vec(2), k=5, reinforce=False)] == ["secret of A"]
        assert not any(isinstance(v, (list, dict)) for v in vars(PodMemory).values())
        ok("isolation: pods share no entries; vectors/meta copied in and out; no class-level state")

        pa = os.path.join(d, "node_a", "grace", "lightmem.json")
        pb = os.path.join(d, "node_b", "grace", "lightmem.json")
        a.save(pa)
        b.save(pb)
        ra = PodMemory.load(pa, "node_a", clock=clk)
        assert [e.text for e in ra.entries()] == ["secret of A"]
        nid = ra.add(vec(3), "after reload")
        assert nid not in {e.id for e in a.entries()} or nid > max(e.id for e in a.entries())
        for path, pod in ((pa, "node_b"), (pb, "node_a"), (pb, "node_c")):
            try:
                PodMemory.load(path, pod)
                raise AssertionError(f"{pod} loaded {path}")
            except MemoryOwnershipError:
                pass
        own = {"slot": "node_a", "character_id": "grace", "version": "1.0"}
        oa = PodMemory("node_a", owner=own)
        oa.add(vec(4), "char state")
        po = os.path.join(d, "owned.json")
        oa.save(po)
        assert len(PodMemory.load(po, "node_a", owner=own)) == 1
        try:
            PodMemory.load(po, "node_a", owner=dict(own, version="2.0"))
            raise AssertionError("version bump must not reuse state")
        except MemoryOwnershipError:
            pass
        assert len(PodMemory.open(os.path.join(d, "none.json"), "node_c")) == 0
        ok("isolation: saved store reloads for its owner; other pods / slot+character+version refused")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_with_affect_encoder():
    from encoders import AffectEncoder
    enc = AffectEncoder()
    m = PodMemory("node_c", encoder=enc, prune_below=0.0)
    m.remember("The debtor offered to pay half the balance in March.")
    m.remember("I felt furious when they threatened to sue.")
    m.remember("Lunch was a sandwich.")
    top = m.recall("pay half the balance in march", k=1)[0]
    assert top.text.startswith("The debtor offered"), top.text
    assert next(iter(m._entries.values())).space == enc.id
    ok("encoder: remember/recall by text with the AffectEncoder (space = encoder id)")


def main():
    test_decay()
    test_recall_and_reinforce()
    test_prune()
    test_capacity()
    test_consolidate()
    test_spaces()
    test_pod_isolation()
    test_with_affect_encoder()
    print(f"\nlightmem selftest: {len(PASSED)} checks passed")


if __name__ == "__main__":
    main()
