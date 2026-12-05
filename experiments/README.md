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
| `match.rounds` | rounds per pairing |
| `match.swap` | replay each pairing with roles swapped |
| `match.scenarios` | number of debt scenarios per match |
| `match.max_turns` | turns per match |
| `match.k` | notes retrieved per turn; **`0` turns retrieval off** |
| `run.reset_at_start` | `true`: move each seated character's `emotion_model.json` and `wins.jsonl` to `mem_banks/_archive/<run_id>/<slot>/<character>/` and rebuild its RAG index. `false`: keep state, so learning also carries across runs |
| `run.seed` | best effort: sets `PYTHONHASHSEED` (and `--seed` if the match script ever accepts it) |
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
