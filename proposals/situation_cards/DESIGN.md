# Situation cards (v2 character matches)

Source: the "Negotiation chain redesign proposal" doc and Addi's answers to its
decisions (2026-12-06). This replaces the single debt scenario (`debt_001`,
which had no possible deal and a prompt that forced a polite "PROFESSIONAL debt
collection agent" voice in 1 to 2 sentences) for character matches. The debt
CSVs stay as they are for the paper benchmark runs (`--source debt`).

## Addi's decisions

| Question | Answer | What the code does |
|---|---|---|
| One scored number, or a multi-issue package as points? | **Use points.** | Every card is a package of 2 to 5 issues; each side scores a package with its own private points table. |
| Approve the ten families? | **Plan to expand them naturally from character-card input.** | Ten families ship now; the expansion plan is below. |
| Lap 2: new cards or a replay? | **"No lap 2. Ever. One round is the same 3 people talking in the same order, forever. One step is 2 of those people talking."** | One round per run (C→B, B→A, A→C). Further rounds (`--rounds N`, or the next run) are the same three in the same order on **new** cards. Nothing is ever replayed. |
| May a side say things its secret contradicts? | **"Characters should be free to do as they wish."** | The prompt says "You may say anything you choose." No rule about secrets; the manipulation discount still scores each side's lines. |

## A card

One YAML file in `emomas/data/cards/<family>/<id>.yaml`. Schema and checks:
`emomas/character/cards.py`; check them all with `python scripts/validate_cards.py`
(`-v <id>` prints one card's points and every package in its deal zone).

| Field | Holds | Seen by |
|---|---|---|
| `family`, `title`, `tier`, `world` | theme, a 3 to 5 sentence concrete setting, difficulty | both |
| `stake` | dollars at stake (fills the orchestrator's `debt_amount` context) | neither (model context) |
| `issues` | 2 to 5 issues, each with options. The first is the old single number (share, days, fee...); the rest are the proposal's side terms (a guarantee, a public credit, a staged schedule), now scored | both |
| `sides.<opener/responder>.points` | the side's value for every option; its best package is 100 | that side only |
| `reservation` | fewest points the side can accept; **this is `T_i`** | that side only |
| `aim` | the side's best score inside the deal zone (shown, not scored) | that side only |
| `brief`, `secret`, `walk_away`, `clock_cost` | why it matters, one true hidden fact, its outside option, what each turn costs it | that side only |
| `clock.turns` | turn limit, 8 to 14 | both |
| `events` | 0 to 2 scripted world lines at set turns | both, at that turn |

**Deal zone, guaranteed.** The validator enumerates every package and refuses a
card where no package gives both sides their reservation. Each side's points
differ in priority, so the zone holds trades (I give you the oath, you give me
the days), not only splits.

**Tiers (curriculum).** Tier 1: 15 to 60% of packages are in the zone, no
events. Tier 2: 7 to 30%, up to one event. Tier 3: 1 to 12%, one or two events.
A slot draws all its tier 1 cards first, then tier 2, then tier 3. The
near-miss/curriculum work builds on this `tier` field.

## Scoring: the paper's math, unchanged

`O_i = (A_i − T_i) / T_i` (`higher_is_better`), `R = clip(O_i, −1, 1) · (1 − m)`,
walk-away and timeout score 0, all as before. Points only change what the
numbers mean:

- `A_i` = the side's own points for the agreed package.
- `T_i` = the side's **reservation**. A deal at the reservation scores 0, exactly
  like walking away, and every better deal scores above 0. (With `T_i` set to an
  ambitious target instead, every realistic deal would score below 0 and walking
  away would always look better than agreeing.)
- Q-learning, game theory, the Bayesian orchestrator and the coherence agent are
  untouched. The gap the emotion model sees is the points a side gives up
  between its own last offer and the other side's, in its own table; "large" is
  still "above 25% of `T_i`". The manipulation estimator reads offers as the
  reader's own points.

## The match (`emomas/character/card_match.py`)

- The first-named slot of each pair opens: it plays the card's `opener` side
  and speaks first. Roles come from the card.
- Moves (last or first line only, never the prose): `OFFER: key=option; ...`
  naming every issue, `OFFER: none`, `ACCEPT`, `WALK`.
- A deal: `ACCEPT` of the other side's last offer, or offering exactly the
  package the other side last offered. (The proposal's "within 1 unit" rule has
  no meaning for packages; exact package match replaces it.)
- Events are added to both sides' view of the dialog at their turn, labelled
  "[The world]".
- Each match draws the next card from the **opener's** own queue
  (`emomas/data/cards/queues.yaml`; one family per queue, so a round never
  repeats a card). The count is kept in `mem_banks/<slot>/card_draws.json`, so
  the next run continues where this one stopped.

## The prompt (`PromptTemplates.get_card_prompt`)

System message: the character, unchanged (voice, hard rules, retrieved notes).
User message, in order: the role brief and secret, the private points table,
the public facts, issues and clock, the dialog, the private read, then **how the
character feels right now** ("You are angry. Let the anger be heard in your
words..."), and "Speak as yourself, in 2 to 5 sentences". Dropped: the
"PROFESSIONAL debt collection agent" frame, the emoji rule list, "never copy
their number", and the 1 to 2 sentence cap.

## Plan: growing theme families from character input

Addi: "make plan to naturally expand and add theme families driven by character
card generated input." Proposed, not built in this PR:

1. **Source.** Each character file already states its theme (`## Objective-queue
   theme`), disposition, hard rules and preferred emotions; its own
   `wins.jsonl` (and near misses, once mined) show which situations it handles.
2. **Draft.** `python scripts/cards.py propose --slot node_c` sends that
   character's theme section and its recent results to the model in its
   offline role (CLAUDE.md §4: scenario distillation, negotiation only) with the
   card schema, asking for one new family: a name and three cards, tiers 1 to 3.
   The character itself never sees another slot's cards or state.
3. **Gate.** Drafts land in `emomas/data/cards/_drafts/<family>/` (not loaded).
   `validate_cards.py` must pass (deal zone, tiers, no filler), and a family is
   dropped as a near-duplicate if its worlds embed above cosine 0.88 to an
   existing family's (the dataset's dedup rule).
4. **Adopt.** Addi reads the draft, edits it like the character notes, moves it
   out of `_drafts/` and adds the family to the proposing slot's line in
   `queues.yaml`.
5. **Trigger.** Run `propose` when a slot has played every card in its queue
   (its draw count wraps), and whenever a new character is seated, so a new
   character brings its own themes.
