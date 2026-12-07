# Experiments

`scripts/run_experiment.py` runs character matches from presets. It wraps
`scripts/run_character_match.py` (all match logic stays there), starts or checks
the two llama-servers, and records every match in one results file you can use
to compare runs.

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment.py --preset base --dry-run
.\.venv\Scripts\python.exe scripts\run_experiment.py --preset no_retrieval
.\.venv\Scripts\python.exe scripts\run_experiment.py --sweep base,no_retrieval,high_rounds
.\.venv\Scripts\python.exe scripts\run_experiment.py --preset base --set match.k=5 --set slots.b=example_experimental
```

## Presets and inheritance
A preset is `experiments/presets/NAME.yaml`. Each one inherits `base.yaml`: the
config is **base deep-merged with the preset file**, so a preset lists only the
keys it changes (nested keys merge; lists and plain values replace). Several
`--preset` flags merge in order. `--set key.path=value` overrides are applied
last (values are parsed as YAML, so `5`, `true` and `null` are typed).
`--sweep a,b,c` runs one run per preset, each built the same way.

To add a preset, create a small file, e.g. `experiments/presets/short.yaml`:
```yaml
run:
  name: short
match:
  max_turns: 4
```

## Knobs
| key | meaning |
|---|---|
| `slots.a/b/c` | character id seated in node_a/b/c for this run (overrides `slots.yaml`) |
| `match.pairs` | which slots meet, e.g. `"a-b,b-c,c-a"` |
| `match.rounds` | rounds of the loop; each match draws a fresh situation card from the opener's queue (never a replay) |
| `match.swap` | replay each pairing with roles swapped |
| `match.scenarios` | debt path only (`--source debt`): number of debt scenarios per match |
| `match.max_turns` | turns per match on the debt path; situation cards use their own clock (8 to 14 turns) |
| `match.k` | notes retrieved per turn; **`0` turns retrieval off** |
| `run.reset_at_start` | Default `false`: keep state, so learning carries across rounds and runs. `true` (one-off fresh starts only): move each seated character's `emotion_model.json` and `wins.jsonl` to `mem_banks/_archive/<run_id>/<slot>/<character>/` and rebuild its RAG index |
| `run.seed` | best effort: sets `PYTHONHASHSEED` (and `--seed` if the match script ever accepts it) |
| `learning.step_reward` | `true`: per-turn Q-learning reward for closing the offer gap (potential-based, `Φ = −gap/|target|`) minus `manip_penalty` × that line's manipulation posterior. Off = the paper's terminal-only reward |
| `learning.step_weight` / `learning.manip_penalty` | scale of the gap term (default 1.0) / cost per unit of line manipulation (default 0.5) |
| `learning.double_q` | `true`: Double Q-learning (two tables, policy reads their mean) |
| `learning.gap_tiers` | `2` (paper, 392 states) or `4`: near_win / narrowing / stalled / wide (784 states). A saved 2-tier Q-table is not loaded into a 4-tier run |
| `servers.manage` | `true`: start any server not already answering, stop it on exit. `false`: only health-check; start the servers yourself |
| `servers.chat/embed` | exe, model, host, port, model name, extra llama-server args |

Within one run, learning always carries across matches: the whole matrix runs in
one `run_character_match.py` call. A server that was already running is used and
never stopped.

## Results
- `experiments/results/<run_id>/`: `config.resolved.yaml`, `manifest.json`,
  `match.stdout.log` / `match.stderr.log`, server logs, and `matches/*.json`
  (copies of the match results). `run_id` is `<preset>_<UTC timestamp>`.
- `experiments/results/results.jsonl`: one row per match across all runs (run_id,
  preset, slots, pair, round, scenario, agreement, per-role utility / reward /
  manipulation, turns, seconds, k, rounds, seed). Compare sweeps here.
- Results are gitignored.

## Limits
- Domain is **debt only**: the scenario file is hard-coded in
  `run_character_match.py`.
- Reproducibility is **approximate**: the model server's sampling is not pinned,
  and `run_character_match.py` has no seed option yet.

## Listening while it runs
In a second terminal:
```powershell
.\.venv\Scripts\python.exe scripts\listen.py              # follow the live feed
.\.venv\Scripts\python.exe scripts\listen.py --thoughts   # with each private evaluation line
.\.venv\Scripts\python.exe scripts\listen.py --speak      # read it aloud (Windows voices)
.\.venv\Scripts\python.exe scripts\listen.py --who grace --replay 40
```
The feed is `experiments/live/feed.jsonl` (gitignored). Message a character
between cycles with `scripts\message.py` (see `characters/README.md`).

## Orchestrated tasks
```powershell
.\.venv\Scripts\python.exe scripts\orchestrate.py "Plan a fair repayment schedule for a bakery's overdue invoices"
.\.venv\Scripts\python.exe scripts\orchestrate.py --effects   # each character's measured emowrap effect
```
The task is split into three parts, one per seated character, and merged into
one answer. Each part is also answered by the same model without the character,
and a blind judge scores both, so every task measures how much each emowrap
helps or hurts its agent per kind of part; those measurements steer who gets
which part next time. Servers and slots come from the presets (`--preset`,
`--set`). Output: `experiments/results/orchestrator/<task_id>/result.{json,md}`.
A task costs 14 model calls (1 split, 6 answers, 6 judge calls, 1 merge), plus
one reply per delivered message.

The judge is not told which answer had the character, but it can often tell
from the voice, and one sample per arm mixes the emowrap with generation luck.
`--preset orchestrator_measured` turns on the fixes (each is off by default;
`emomas/orchestrator/config.py`): a neutral rewrite of both answers before
judging, a blindness check (how often the judge spots the persona; 50% =
blind), an A/A pair per part (neutral vs neutral) whose spread sets the
posterior's noise, and leaving out rows measured while the character had
operator messages. Every ledger row now records the message and note counts
and `finish_reason` per arm. `--effects` prints these diagnostics.
