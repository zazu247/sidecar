# EmoMAS Sidecar

An on-device, privacy-preserving multi-agent **negotiation** system built on
[EmoMAS](emomas/README.md) (ACL 2026). Three isolated reasoning pods, each
seated with a swappable *character*, negotiate against each other, learn their
emotional strategy online, and are scored by an external verifier that rewards
good outcomes and discounts manipulation.

The project runs no security tooling of any kind. See the scope guardrail in
[`CLAUDE.md`](CLAUDE.md#0-scope-guardrail-read-first--do-not-violate).

## How it fits together

```
          slots.yaml seats one character per slot
   ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
   │   node_a     │     │   node_b     │     │   node_c     │
   │ character +  │────▶│ character +  │────▶│ character +  │──┐
   │ EmoMAS core  │     │ EmoMAS core  │     │ EmoMAS core  │  │  vector-only ring
   │ own Postgres │     │ own Postgres │     │ own Postgres │  │  (HMAC per link)
   └──────▲───────┘     └──────▲───────┘     └──────▲───────┘  │
          └────────────────────┼────────────────────┼──────────┘
                               │ push-only, signed rewards
                        ┌──────┴───────┐
                        │   verifier   │  utility × (1 − manipulation rate)
                        └──────────────┘
   shared stateless model server (vLLM or llama.cpp) · write-only Cairn dashboard
```

- **Pods are sealed from each other.** Each has its own database, keys, memory
  bank and objective queue; the only thing that crosses between pods is a
  compact signed vector on the one-way ring A→B→C→A.
- **The verifier** scores each finished negotiation with the utility formula
  and a Bayesian manipulation estimate, then pushes a signed reward to the
  owning pod only.
- **Characters** are files (`characters/<id>/character.md` plus `notes/`), so a
  persona can be swapped without touching code. State is kept per slot *and*
  character under `mem_banks/`.

The full design, isolation rules and build phases are in
[`CLAUDE.md`](CLAUDE.md); component designs are under [`proposals/`](proposals/).

## Repository layout

| Path | What it is |
|---|---|
| `emomas/` | EmoMAS core (orchestrator, game-theory / RL / coherence agents, LLM negotiators) plus the sidecar additions: `character/` (character matches), `dataset/` (per-pod evolving dataset and harvester), `ring/` (vector-ring daemon), `encoders/` (semantic and affect encoders for ring vectors), `memory/` (per-pod decaying memory), `reward_channel.py` |
| `verifier/` | Objective verifier: per-node queues, manipulation-discounted reward, signed reward dispatch |
| `characters/` | Character library and template ([README](characters/README.md)) |
| `experiments/` | Preset-driven experiment runner config ([README](experiments/README.md)); results stay local |
| `scripts/` | Command-line tools: match runner, experiment runner, character tool, isolation checks, data utilities |
| `proto/` | `ring.proto`, the ring packet schema (stubs are pre-compiled in `emomas/ring/ring_pb2.py`) |
| `proposals/` | Design documents for the reward channel, character dialogue and everyday domains |
| `cairn/` | Vendored Cairn observability server (only `cairn-server` is used) |
| `docs/` | Running locally, change history |
| `tests/` | pytest entry point that runs every component self-test |

## Getting started

Requires Python 3.10+ (3.11 recommended).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt          # enough for lint and all self-tests
pip install -r emomas/requirements.txt -r emomas/requirements.pod.txt   # full runtime
```

### Run the checks

```bash
ruff check .                         # lint
pytest                               # every component self-test (no models or GPU needed)
python scripts/characters.py validate
python scripts/validate_cards.py     # situation cards: deal zones, points tables, queues
python scripts/check_isolation.py    # static isolation check (needs Docker Compose)
```

### Run character matches

Matches run on the host against a local llama.cpp `llama-server` (chat and
embedding models). The experiment runner can start the servers for you; set
their paths in `experiments/presets/base.yaml`.

```bash
python scripts/run_experiment.py --preset base --dry-run   # show the resolved config
python scripts/run_experiment.py --preset cbacba           # the default C→B→A loop: one round, three fresh situation cards
```

See [`experiments/README.md`](experiments/README.md) for presets, knobs and
where results are written, and [`characters/README.md`](characters/README.md)
to add or swap a character.

### Run the full container stack

See [`docs/running-locally.md`](docs/running-locally.md) for secrets, the model
server and Docker Compose.

## Configuration and secrets

Nothing secret is committed. Local-only files are gitignored:

| File / folder | Purpose | Create it with |
|---|---|---|
| `.env` | Postgres passwords, model name | `cp .env.example .env` |
| `emomas/.env` | API keys for the upstream EmoMAS experiments | `cp emomas/.env.example emomas/.env` |
| `secrets/*.key` | HMAC keys for the ring and reward channel | `./gen-ring-secrets.sh` |
| `mem_banks/` | Per-slot, per-character learned state | created on first run |
| `experiments/results/` | Run outputs | created on first run |
| `docker-compose.slots.yml` | Per-slot mounts generated from `slots.yaml` | `python scripts/apply_slots.py` |

## Contributing

- Work on a branch and open a pull request; CI runs lint, the self-tests and
  the isolation check.
- Keep each change small and focused; add or extend the component's
  `selftest.py` when behaviour changes (it is picked up by `pytest`
  automatically).
- Text files use LF line endings (enforced by `.gitattributes`).

## License

The vendored projects keep their upstream licenses: EmoMAS (`emomas/`) is
MIT and Cairn (`cairn/`) is AGPL-3.0. See the `LICENSE` file in each
directory. The rest of the repository has no license file yet, so it is not
licensed for reuse.
