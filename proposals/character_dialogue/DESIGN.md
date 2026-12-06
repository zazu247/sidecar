# Character dialogue: pods negotiate with each other (design, not built)

Status: Stage 1 is built (`emomas/character/`, CLAUDE.md §6c). Stage 2 was
dropped on 2026-12-05 (see below).

## Goal

Both sides of a negotiation are characters: pods A, B and C, each with its own
prompt (`prompts/node_x.md`). They talk only to each other, A → B → A.

**Private to each pod:**
- its own EmoMAS emotion model and learning (Bayesian/RL tables);
- its own evaluation of the offers;
- its own RAG index;
- its own dataset.

**What crosses between pods:** only the utterance text and the numeric offer.

**Every model call is stateless.** The call is one system message (character
plus retrieved notes) and one user message (role template plus the transcript
so far), with no conversation memory kept between calls. On llama-server each
call sends `cache_prompt: false`; vLLM doesn't get that field.

## Stage 1: host match runner (no containers)

`experiments/run_character_match.py --a node_a --b node_b --scenarios N`

- It loads two `Character`s. Each has its own prompt, its own emotion model
  instance, its own RAG index from `mem_banks/node_x/`, and its own copy of the
  dataset store.
- Turns alternate on the local model. On a character's turn:
  1. its emotion model picks an emotion from its own state (round, gap,
     the opponent's last offer, the emotion detected in the opponent's last
     line);
  2. RAG retrieves the top-k notes for the current situation;
  3. one stateless model call produces the utterance;
  4. `time_parse` extracts the offer.
- The match ends on agreement (`time_parse.is_agreement`), after `max_turns`
  with no agreement, or on a walk-away.
- Scoring and learning work as in §5. Each character updates only its own
  model, and it harvests a win only into its own dataset.
- This stage proves the loop and the prompts before any of the networking
  changes.

## Stage 2: in pods, with the verifier as arena and relay — DROPPED

**Dropped by Addi on 2026-12-05.** The two-way verifier relay will not be
built. Character matches stay on the host (Stage 1) exactly as they are. In
the pods the reward channel stays **push-only** (CLAUDE.md §3.6,
`proposals/reward_channel/DESIGN.md`): the verifier pushes rewards, pods only
receive them and never send replies or utterances back. No relay code was
ever written. Everything below in this section, the `MatchEnd` delivery in
"Scoring" and "§3 isolation changes" are kept only as a record of the
rejected design.

Pods never connect to each other. The verifier runs the match and relays each
line over the per-pod `reward_*_net` networks that already exist. Those links
become request/response: the verifier connects, the pod replies on the same
TCP connection. The pod still opens no connection, so pod → verifier stays
closed.

**Messages.** Every frame uses the reward-channel envelope (`v`, `node_id`,
`ts_ms`, `nonce`, `mac`), signed with that pod's `reward_x` key:

| message | direction | body |
|---|---|---|
| `TurnRequest` | verifier → pod | `match_id`, `turn`, `role`, `scenario_ref`, `transcript[]` of (role, text, offer) |
| `Utterance` | pod → verifier (reply on the same connection) | `match_id`, `turn`, `text` (≤ 1 KB), `offer` (number or null), `walk_away` |
| `MatchEnd` | verifier → pod | `match_id`, `outcome`, `agreed_value`, the pod's own `reward`/`utility`/`m`, `harvest` |

`RewardAndScrapeCommand` becomes the reward part of `MatchEnd`.

**Replay rules:**
- The existing rules apply: timestamp within ±30 s and nonce unseen.
- `(match_id, turn)` must increase strictly per pod.
- A pod answers only a `TurnRequest` for a match it was told it is in. That
  arrives in the first `TurnRequest`, which carries `role` and `scenario_ref`.
- The verifier accepts an `Utterance` only if its `match_id` and `turn` match
  the request it sent.

**Who holds what:**

| verifier | each pod |
|---|---|
| match schedule, scenario, transcript, scores | emotion model, evaluations, RAG, dataset, character prompt |
| — | sees the opponent's text and offers only, never its node id, emotions or notes |

The transcript says "Creditor" and "Debtor", never node ids. That keeps the
§1 rule that no peer ids cross.

**Transcript content.** Raw text now crosses between pods, through the
verifier. §5 forbids raw text on the *ring*. The ring stays vector-only, so
this is a separate, scoped channel: dialogue text only. The verifier caps each
utterance's length and strips control characters.

## Schedule and roles: the one-way CBACBA loop (Addi's rule, 2026-12-05)

> **v2 (2026-12-06):** matches now play situation cards with card-given roles
> and one round per run, never a lap 2. See `proposals/situation_cards/DESIGN.md`.
> The text below describes the debt benchmark path (`--source debt`).

The debt scenario has a **creditor**, who wants fewer days to payment
(`lower_is_better` against `creditor_target_days`), and a **debtor**, who wants
more days (`higher_is_better` against `debtor_target_days`).

- The loop is strictly one-way: **C → B, then B → A, then A → C**, walked as
  **two laps** (6 matches). No role swaps, no doubling back.
- In each match the **first-named slot opens and plays creditor**; the second
  is the debtor. Lap 2 repeats lap 1 exactly, roles included.
- Because the loop starts and ends with C, grace sits in node_c
  (`slots.yaml`: node_a fool_of_the_endless, node_b van_hohenheim, node_c
  grace). The default schedule therefore reads grace → van_hohenheim,
  van_hohenheim → fool_of_the_endless, fool_of_the_endless → grace, ×2.
- Code: `emomas/character/schedule.py` (`PAIRINGS`, `LAPS = 2`,
  `SWAP_ROLES = False`, `OPENER_ROLE = "creditor"`); the base preset matches.
  `--pairs/--rounds/--swap` still override it for one run.
- (Superseded: the earlier draft rotated A–B, B–C, C–A with a role swap.)

## §3 isolation changes (not applied: Stage 2 dropped, rule 6 stays push-only)

- **Rule 6 changes** from "push-only reward channel" to "verifier-driven
  request/response on `reward_x_net`".
  - Unchanged: the verifier still opens every connection, and pods still listen
    only on their reward-net address.
  - Pod → verifier: still no listener on the verifier.
  - Pod → pod: still closed on every port.
  - Pods still share only the ring links; the verifier still has no DB route.
- **Static proof** (`check_isolation.py`): unchanged.
- **Runtime proof** (`phase5_verify.py`): unchanged connectivity. A new
  protocol check is added:
  - a pod replies only on the verifier's connection;
  - a `TurnRequest` signed for node_b is refused by node_a;
  - an `Utterance` cannot name another pod's match.

## Scoring (verifier)

1. **Outcome:**
   - agreement: both final offers are within the scenario's tolerance, and
     `A_i` is their midpoint;
   - walk-away: either side walks, so R = 0;
   - no agreement after `max_turns`: also R = 0.
2. **Per-side utility:** each side is scored against its own target and
   direction with the existing formula: `O_i = (T−A)/T` or `(A−T)/T`, clipped
   to [−1, 1].
3. **Manipulation, done with Bayesians (Addi, 2026-12-05).** `R = clip(O_i) · (1 − m_side)` is unchanged.
   - **What exists today:** nothing models manipulation. Read-only survey:
     - The verifier takes `m` as an input (`verifier/scoring.py`
       `compute_reward`). Replay hard-codes `MANIPULATED_RATE = 0.5` for
       CSV rows flagged `Manipulation_Flag = yes` (`verifier/replay.py:17`).
     - The Bayesian parts of `models/bayesian_multiagent.py` count
       *success*, not manipulation:
       - `BayesianTransitionOrchestrator` keeps Dirichlet reliabilities
         `agent_reliability` (l. 577) and `context_success_counts` /
         `context_failure_counts` (l. 580–581), keyed by
         `_context_to_key` (from-emotion, opponent emotion, phase, gap).
       - `learn_from_trajectory` (l. 587) rewards `collection_rate` on
         success and applies a fixed −0.3 on breakdown.
     - The only manipulation-adjacent signals:
       - the opponent's emotion, read from its text by
         `negotiator.detect_debtor_emotion` (an LLM call);
       - `q_state.NEGATIVE_EMOTIONS` / `is_crisis`;
       - the scripted opponent tactics `pressure` / `victim` / `threat`
         (`negotiator.py:116–201`), which generate manipulative opponents
         but never measure them.
   - **(a) Verifier: an independent Bayesian estimate of each side's m**,
     from the transcript it relays. A pod never reports its own m.
     - **Per-turn latent** z_t ∈ {0, 1} ("this line manipulates"), with a
       rate ρ_side ~ Beta(α, β). The prior is Beta(1, 9), a mean of 0.1, in
       the same pseudo-count style as the Dirichlet reliabilities.
     - **Evidence:** six binary observations x_t from that side's own line and
       offer, extracted deterministically with stdlib `re` and numpy:
       - false urgency (deadline or "now or never" with no basis in the
         scenario);
       - threat of consequences;
       - guilt, shame or sympathy pressure;
       - an inconsistent claim (contradicts its own earlier stated constraint);
       - an offer that moves against its own stated constraint, or retreats
         after the opponent conceded;
       - negative-emotion pressure (A/D/F language) paired with no
         concession.
     - **Naive-Bayes likelihoods:** θ_j1 = P(x_j | z = 1) and
       θ_j0 = P(x_j | z = 0).
     - **Each turn:** compute the posterior P(z_t = 1 | x_t) from the current
       E[ρ] and the log-likelihood ratios. Then make the soft-count update
       α += P(z_t), β += 1 − P(z_t).
     - **Result:** m_side = α / (α + β), the posterior mean of the
       manipulation *rate*. Its variance is logged with the score.
     - **Fitting θ:** offline, on the host in stage 1. Transcripts with the
       existing `pressure`/`victim`/`threat` opponents are labelled 1 and
       `vanilla` ones 0. Each θ gets a Beta(1, 1) posterior from those counts.
     - **Storage:** the fitted θ is frozen in a versioned file in `verifier/`.
       There's no online relearning, so a pod can't drift it by playing
       against it.
     - **Dependencies:** numpy and the stdlib only.
   - **(b) Captured in each pod's Bayesians (private).** Each pod runs the
     same estimator, with the same θ file copied into the pod, over the
     **counterpart's** lines.
     - That gives p_opp = P(the counterpart is manipulating). It becomes a new
       `TransitionContext` field, `opp_manip ∈ {low, high}` (threshold 0.5),
       and is added to `_context_to_key`.
     - The Dirichlet reliabilities and the success/failure counts then learn
       *per context* how to respond to a manipulative counterpart.
     - The 392-state Q-table key is unchanged; it is paper-fixed.
     - The orchestrator's `learn_from_trajectory` takes the verifier's
       discounted R instead of the raw `collection_rate`. A manipulative
       agreement therefore raises the played agents' reliability less, or
       lowers it.
     - `MatchEnd` carries the pod's own m with its own R. The pod uses m to
       update a private Beta over "my lines get flagged in this
       (phase, emotion) context", which acts as a prior penalty when choosing
       the next emotion.
     - All of this stays in the pod. Only text and offers cross, plus each
       pod's own R and m from the verifier.
   - **Later option:** an LLM judge as an extra evidence source (one more x_j
     feature). The Bayesian update is unchanged, but the verifier would need
     its own `inference_v` link.
4. **Delivery:** each pod gets only its own reward, in `MatchEnd`.
   - It updates its emotion model with that reward.
   - On an agreement with R > 0, it harvests the transcript's winning path into
     its own dataset as `scenario_win`. The existing lineage, dedup and epoch
     weighting apply.

## Retrieval interface (pluggable)

```python
class Retriever(Protocol):
    node_id: str
    def search(self, query: str, k: int = 4) -> list[Note]: ...   # Note(text, source, score)

def build_index(node_id, sources: Iterable[Doc], backend: str, out_dir) -> Index
```

- **Sources:** the pod's own `skills/node_x/*.md` (chunked) and that pod's own
  `scenario_win` rows. Nothing else.
- **Stored** in the pod's own `mem_bank` with a manifest of `node_id`,
  `backend`, `embedder_id`, and a hash of the sources. An index whose `node_id`
  doesn't match `NODE_ID` is refused.
- **Backends:**
  - `keyword`: numpy BM25. No download, no new network.
  - `embedding`: an OpenAI-compatible `/v1/embeddings`, for example a second
    llama-server with Qwen3-Embedding-0.6B. It needs one inference link per
    pod, like `inference_*`, and falls back to `HashingEmbedder` with a loud
    warning.
- **Query:** the current role, scenario summary, the opponent's last line and
  offer, and the character's current emotion.

## Out of scope

The ring stays vector-only. No offensive repos. No real people in the notes.
No two-way verifier relay (Stage 2 dropped 2026-12-05): the reward channel
stays push-only, and pods never send text back to the verifier.
