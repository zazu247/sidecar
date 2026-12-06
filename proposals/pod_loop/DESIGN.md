# Pod negotiation loop (design)

Status: built (wrap-up item 4). Outcome intake by outbox volume, chosen by
Addi on 2026-12-06 over "verifier collects over :9200" (too close to the
dropped Stage 2 relay) and "pod scores itself" (a pod would report its own m).

Code: `emomas/pod_loop.py`, `emomas/outbox.py`, `emomas/reward_channel.py`
(objective kind), `verifier/intake.py`, `verifier/loop.py`,
`verifier/net_dispatch.py` (`assign`), `verifier/__main__.py`,
`scripts/make_objectives.py`, `relay/tcp_relay.py`, compose and
`scripts/check_isolation.py` (check 10). Test: `python scripts/pod_loop_selftest.py`.

## Loop

1. **Objective by push.** A pod cannot reach the verifier, so the verifier
   pushes the next `Objective` to the pod's :9200 in the reward-channel frame
   with `"kind": "objective"` (the MAC covers `kind`, so a reward frame cannot
   be relabelled). The pod replies only `{"ok", "reason"}`: accepted, busy,
   wrong node or unsupported dataset.
2. **Scenario and row.** The pod loads the debt scenario by index from its own
   copy of the CSV, checks the target matches the objective, and finds the
   matching `skill_seed` row in its own dataset (target, balance, days
   overdue, sector; exactly one match or none). That row id is what a win
   harvests from.
3. **Negotiation in the pod.** `play_match(..., score=False)`: the pod's seated
   character is the creditor; the debtor is an in-pod "house debtor" with no
   character file, notes or saved state (tactic `vanilla`). Pods never talk to
   each other. Same stateless calls and cache clearing as character matches.
4. **Outcome to the outbox.** One file per objective in `/outbox` (the pod's
   own named volume): objective id, role, row id, and the transcript (turn,
   role, move, offer, text), plus the pod's own reading as `claimed`. Signed
   with the pod's reward key, written to a temp file and renamed. No m, no
   reward.
5. **Verifier intake.** The verifier mounts all three outboxes read-only and
   polls them. Per file: MAC under that node's key, node id equals the outbox's
   node, objective active and owned by that node, role matches the dataset.
   It then judges the transcript itself (agreement only when a turn offers or
   accepts exactly the other side's last offer, and nothing follows it; the
   `claimed` block is ignored), measures m from the pod's own lines with the
   frozen Bayesian estimator, and calls `complete()`. A failed reward push is
   kept and retried.
6. **Reward and learning.** The reward arrives on :9200 as before: the pod
   harvests into its own dataset (agreement, R > 0, a row id), and the
   character's emotion model learns from that reward, not from any in-pod score.

**One at a time.** The verifier keeps one objective in flight across all three
pods, because they share one model server. Order `LOOP_ORDER`
(default node_c, node_b, node_a). A refused push is requeued; after 3 it is
abandoned. No outcome within `LOOP_TIMEOUT_S` (default 30 min): abandoned with
no reward, and a late file is refused as not active.

## Isolation

- Unchanged: the verifier listens on nothing and joins only the reward nets;
  pod → verifier stays closed at the network level.
- New: `outbox_a/b/c` named volumes. Each pod mounts only its own, writable, at
  `/outbox`; the verifier mounts all three read-only at `/outbox/<node>`; no
  other service mounts them (`check_isolation.py` check 10).
- What leaves a pod: the transcript of its own negotiation, as a file, to the
  verifier only.
- The verifier image is stock Python plus numpy (`verifier/Dockerfile`), for
  `emomas/character/manipulation.py` and its theta, mounted read-only.

## Model from Docker (RX 570)

`llm_relay` (profile `hostllm`) is a byte-for-byte TCP relay answering as
`coherence_vllm` on the three inference links and forwarding to one fixed host
port (`HOST_LLM_TARGET`, default `host.docker.internal:8080`). It is the only
member of `host_llm`, the one non-internal network it needs to reach the host.
Run it instead of `coherence_vllm`, never both (same name on the links), with
`LLM_SERVER=llamacpp`.

## Not covered yet

- Datasets other than debt (wrap-up item 7 adds the prompts).
- Telemetry to Cairn (item 6) hooks in at steps 3 and 6.
- The runtime proof (`phase5_verify.py`) does not yet probe the outbox mounts or
  llm_relay; check 10 covers them statically.
