# Verifier → pod reward channel (design)

Status: implemented. Code: `verifier/net_dispatch.py`, `verifier/__main__.py`,
`emomas/reward_channel.py`, wired in `emomas/pod_entry.py` and
`docker-compose.sidecar.yml`.

## Problem

`ObjectiveVerifier` delivers `RewardAndScrapeCommand` to in-process callables.
The pod side (`pod_entry.reward_sink` → `dataset.handle_reward_command`) exists,
but there was no transport between the two, and §3 gave pods no network to the
verifier.

## Design

**Topology.** One dedicated network per pod: `reward_a_net`, `reward_b_net` and
`reward_c_net`.
- Each is `internal: true` and has exactly two members: `verifier` and that pod.
- The verifier joins only these three networks. It is on no `pod_*_net`, so it
  has no route to any database, and it has no ring, inference or Cairn link.
- The verifier publishes no port and has no egress.
- A pod gains only a route to the verifier. Pods still share a network only with
  their ring neighbour.

**Listener (pod).** `emomas/reward_channel.py` runs a small TCP listener on port
9200.
- It binds to the pod's own address on its reward network, found by a UDP
  "connect" to the `verifier` hostname. It does not bind to 0.0.0.0.
- Ring neighbours share a network with the pod, so binding to 0.0.0.0 would let
  node_b reach node_a's reward port. With the reward-network address, it can't.
- One frame per connection: a 4-byte big-endian length, then JSON of at most
  64 KiB. The listener sends one JSON reply, `{"ok":…, "reason":…}`.

**Frame.**
```
{"v":1, "node_id":"node_a", "ts_ms":…, "nonce":"<32 hex>",
 "cmd":{<RewardAndScrapeCommand fields>}, "mac":"<hex>"}
```
`mac` is HMAC-SHA256(key, canonical JSON of every other field). Canonical JSON
means sorted keys and no whitespace.

**Checks, in order.** The first one that fails rejects the frame and nothing is
called:
1. size and parse;
2. MAC, compared in constant time;
3. `node_id` and `cmd.node_id` both equal the listener's own node id;
4. `|now − ts_ms| ≤ max_skew_ms` (default 30 s);
5. nonce not seen inside the window. Seen nonces are kept only for the window,
   because anything older already fails check 4.

Only then does the listener call the sink: `reward_sink(loader, node_id)`, which
harvests from the pod's own dataset and dedupes by objective id.

**Keys.**
- `gen-ring-secrets.sh` also writes `secrets/reward_{a,b,c}.key`. These are
  separate from the ring keys.
- Each key is a Docker secret. Pod X mounts only `reward_X`. The verifier mounts
  all three reward keys and no ring key.

**Dispatcher (verifier).** `NetworkDispatcher.sinks()` returns one callable per
node for `ObjectiveVerifier(dispatch=...)`.
- Each callable connects only to that node's host, which resolves only over that
  node's reward network, and only with that node's key.
- A rejected or failed delivery raises `DeliveryError`.
- The in-process default dispatch stays unchanged for tests.

`python -m verifier` is the container entrypoint. It builds the dispatcher from
the environment, creates the verifier and idles.

## Where the code changed the intended design

- **No verifier service existed** in compose. I added one: stock
  `python:3.11-slim` with `./verifier` mounted read-only, `read_only: true`,
  user `nobody`, no ports.
- **"Pod → verifier other ports closed"** holds because the verifier listens on
  nothing; the channel is push-only. The runtime proof checks this against the
  verifier stand-in, which also listens on nothing. That makes this check about
  the topology, not a test of the real process.
- **The ring listener used to bind 0.0.0.0:9100.** That let the verifier open
  a TCP connection to a pod's ring port over the reward network. Ring HMAC would
  still have dropped anything it sent, because the verifier holds no ring key.
  It now binds only to the pod's address on the link from its upstream peer:
  `RING_UPSTREAM_HOST` and the same `bind_address` helper (`ring/config.py`).
  As a result, the verifier, the downstream neighbour, vLLM and Cairn can no
  longer connect to it. The ring is now one-way at the socket level as well.
  `RING_LISTEN_HOST` still overrides this, and with neither variable set the
  listener uses 0.0.0.0 for local tests.
- **Outcome intake (pod → verifier) is not part of this change.** Objectives and
  outcomes still enter the verifier in-process. This channel carries only the
  reward.

## Tests

- `verifier/selftest.py`, over a real local socket: valid delivery reaches the
  sink; a tampered MAC, the wrong node, a replayed nonce and a stale timestamp
  are each rejected, and the sink is not called.
- `scripts/check_isolation.py` (static): each reward network has exactly
  {verifier, pod} and is internal; the verifier joins only those networks;
  secrets are per pod; the verifier has no database route.
- `emomas/ring/selftest.py`: the listen host follows the upstream in-link, an
  explicit override wins, and the default is 0.0.0.0.
- `scripts/phase5_verify.py` (runtime): the stand-ins bind with the real
  `bind_address`, mounted read-only.
  - Open: verifier → each pod's 9200; upstream → pod 9100.
  - Closed: verifier → pod 9100; pod → another pod's 9200; downstream → pod
    9100; vLLM or Cairn → pod; pod → verifier; verifier → database, vLLM and
    Cairn; verifier egress.
  - Rerun with the pod listeners bound to 0.0.0.0, the proof fails with 30
    mismatches. So it does detect a regression.
