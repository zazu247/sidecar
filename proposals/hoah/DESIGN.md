# HOAH: situations from an MCP tool, and Bayesian skill cards

Addi, 2026-12-07:

> i want to replace situation cards with a mcp api call. like this is the tool.
> and generate new kinds of situation card baysians based on skills you
> encounter through that api input too. call the api tool HOAH

> i want it to be given emotional query and gives out either as speech or as
> low coherency embedding packets as the user requests.

Addi chose to **define HOAH as a new MCP server in this repo** (over pointing
at an existing server, or having an LLM invent situations).

## What changed

| Before | Now |
|---|---|
| A match drew the opener's next card from `emomas/data/cards` itself | A match calls the MCP tool **HOAH** with the opener's emotional query and asks for **speech**; HOAH returns the situation (in the card schema), its speech, and the negotiation skills it exercises |
| | The card library is now HOAH's backend and the match's **fallback**: if HOAH cannot start, errors, times out, or returns a situation that fails the card validator, the match plays the slot's next library card and records why |
| Ten fixed families | Every skill HOAH returns becomes a new **card kind** for that slot, with a Beta posterior; with `--skill-cards` a share of matches plays a kind card |

`--source hoah` is the new default of `scripts/run_character_match.py` and the
base preset (`hoah:` section). `--source cards` plays the library directly, as
before, and `--source debt` the old CSV path.

## The tool

`emomas/hoah/contract.py` is the contract; `emomas/hoah/server.py` the server
(`python scripts/hoah_server.py`, MCP over stdio, newline-delimited JSON-RPC:
`initialize`, `tools/list`, `tools/call`, `ping`). It needs only PyYAML and
numpy, and it was checked against the official MCP Python SDK client. Any MCP
host can register it: `{"command": "python", "args": ["scripts/hoah_server.py"]}`.

Arguments: `query` (the emotional query, required), `output` (`speech`, the
default, or `packets`), `slot`, `draw`, optional `tier` and `exclude`.

- **speech**: the situation told in words. The query's dominant Ekman class
  (the deterministic affect encoder) picks the register of the opening line.
  Public facts only: title, world, issues and options, clock, the skills'
  levers. Never a side's points, reservation, brief, secret, walk-away or
  clock cost. The payload also carries the `situation` card and `skills`.
- **packets**: numbers only, the ring's split-slice layout (CLAUDE.md §5):
  each public fact, and the query first, as 505 hashed semantic dims + 7 Ekman
  floats, fp16, base64. "Low coherency" is read as low **mutual coherence**:
  packets are kept greedily only while `max |cos|` between their semantic
  slices stays at or below 0.35, so no packet repeats another. The payload
  reports that coherence. No id, title or text crosses, so a match cannot be
  played from packets; this output is for an MCP caller such as the external
  tool orchestrator.

In a match, the emotional query is the opener's own `emotional_register`,
`disposition` and `preferred_emotions` (or `--hoah-query`). Each HOAH speech is
written to the live feed as a `hoah` event, and `scripts/listen.py` prints it
and speaks it with `--speak`. The speech is not added to the characters'
prompts: the prompt is unchanged.

## Bayesian skill cards (`emomas/hoah/skill_cards.py`)

1. **Kinds.** Each skill in a HOAH reply (`name`, `description`, `lever`,
   optional lever `points` and `prior`) is registered in the slot's ledger,
   `mem_banks/<slot>/hoah/skills.json`. The first time a skill is seen it is a
   new kind with `Beta(alpha, beta)` = its prior (the shipped catalog,
   `emomas/data/hoah/skills.yaml`, uses Beta(2, 2)).
2. **Build.** A kind card is the situation HOAH just returned plus the skill's
   lever as one more yes/no issue. Each side's points table is rescaled so its
   best package is 100 again, both reservations are re-picked (nearest the base
   card's) so the deal-zone share fits the base tier, and each aim is the side's
   best score in the new zone. It must pass the library validator. All 30
   cards x 10 shipped skills build.
3. **Choose.** With probability `skill_mix` (0.34) a match plays a kind card:
   each kind's deal rate is Thompson-sampled and the kind nearest 0.5 is chosen
   (the skill the slot is least sure of, at desirable difficulty). It is built
   on the new situation, so nothing is replayed and the one-way round is
   unchanged.
4. **Update.** After the match, credit `c` = 1 for a deal with both rewards
   > 0, 0.5 for a deal where a side's reward is ≤ 0, 0 for no deal;
   `alpha += c`, `beta += 1 − c`. The card is saved under
   `mem_banks/<slot>/hoah/skill_cards/<family>/<id>.yaml` with its kind and
   posterior.
5. **Dataset.** With `--hoah-rows`, each kind card played is written as two
   `skill_seed` rows (one per side) to `mem_banks/<slot>/hoah/skill_rows.jsonl`,
   for the pod to load into its own `emomas_master_dataset`. `skill_seed` is
   the existing Stage-0 origin, so no origin, sampling or scoring rule changes.

## The character loop and verbose logging over MCP

Addi, 2026-12-07: "migrate the whole character loop. and when you do, add
functions in the mcp api for verbose character logging that logs all or some
characters generated text."

The HOAH server now offers five tools:

| Tool | Does |
|---|---|
| `HOAH` | a situation for an emotional query: speech or packets (above) |
| `run_character_loop` | runs the character loop: `run()` of `scripts/run_character_match.py`, the same code the CLI runs, so the rules are the same (one round = C→B, B→A, A→C, new situations, no replay). Arguments: `rounds`, `source`, `query`, `skill_cards`, `skill_mix`, `strict`, `rows`, `max_turns`, `k`, and the one-off `pairs`, `card`, `slot_a/b/c`. Situations come from this server's own HOAH, in process. It starts on a background thread and returns a `run_id`, so the server keeps answering while the characters talk; `wait: true` blocks instead. One run at a time. |
| `character_loop_status` | status, the last progress lines, and per match: card, how it was supplied, skill kind, agreement, each side's points, utility and reward |
| `character_log_configure` | verbose character logging on or off, for all characters (`*`) or chosen ones (character ids and/or slots); `raw` also keeps the model's raw output, `thoughts` the private evaluation line |
| `character_log_read` | the logged text, filtered by characters, match, run, `since`, newest `limit` |

The log (`emomas/hoah/charlog.py`) keeps the **whole** text of every match turn
and every in-character reply to an operator message, for the selected
characters, in `experiments/live/character_log.jsonl` (gitignored). The live
feed cuts turns to 2,000 characters; the log does not. The switch is a file
(`character_log.json`) read on every write, so logging can be turned on, off,
or onto other characters during a run, and a CLI run logs too. It is host-side
and one-way like the feed: no character reads it.

The CLI is unchanged (`python scripts/run_character_match.py`). To call any
tool from a terminal: `python scripts/hoah_call.py <tool> key=value ...`.
While the server speaks MCP on stdout, everything the loop prints goes to
stderr.

## What does not change

Scoring math: `A_i` = own points, `T_i` = reservation,
`O_i = (A_i − T_i) / T_i`, `R = clip(O_i)·(1 − m)`, walk-away 0. No new
learning switch: HOAH and skill cards change which situations are presented,
like the curriculum. Skill cards are off unless `--skill-cards`
(`hoah.skill_cards: true`). HOAH runs on the host, like the verifier; its
ledgers and draw counts are per slot and no slot reads another's.

*Check:* `python emomas/hoah/selftest.py`, and tests 13f and 13g of
`python emomas/character/selftest.py`.
