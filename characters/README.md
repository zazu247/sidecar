# Character library

Each folder here is one swappable character. Slots (the pods `node_a`,
`node_b`, `node_c`) own isolation, networks and keys; `slots.yaml` at the repo
root says which character sits in which slot.

## Make a new character in 3 steps

1. `python scripts/characters.py new my_character` (copies `_TEMPLATE/`), then
   edit `characters/my_character/character.md` and add notes under `notes/`.
2. `python scripts/characters.py validate my_character`
3. Put it in a slot: edit one line of `slots.yaml` (or, for one run only,
   `python scripts/run_character_match.py --slot_b my_character`). For the
   docker stack also run `python scripts/apply_slots.py`.

## State

State lives in `mem_banks/<slot>/<character_id>/` (RAG index, emotion model,
wins), stamped with slot, id and version.
- Swap out and back into the same slot: it resumes.
- Same character in another slot: starts fresh (pods never read another slot's state).
- Bump `version`: starts fresh; the old version's state is refused, not overwritten.

`python scripts/characters.py list` shows the library, the cast and the state on disk.

## The standard file

YAML front matter (schema in `emomas/character/character.py`, `SCHEMA`) and a
free-text persona body. The loader renders the system prompt as: heading from
`display_name` + body + a Style section (opening/concession) + Hard rules (the
shared rules, written for the slot, then the character's own `hard_rules`).
## Talking to a character

`python scripts/message.py grace "Hold at 45 days this time."` (or a slot such
as `b`, or `all`) leaves a message in that character's inbox. At the start of
its next match or orchestrated task it replies once, in character, and keeps the
message in mind for that cycle only. `python scripts/message.py --list` shows
every message, whether it was delivered and the reply. Hear the replies, and
everything else the characters say and feel, with `python scripts/listen.py`.
