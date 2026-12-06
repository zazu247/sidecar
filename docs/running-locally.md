# Running the container stack locally

This bundle is the **defensive build only** (negotiation reasoning + observability
+ vector ring + verifier + dataset). The parked offensive repos
(`artex/ hexstrike/ strix/ pentagi/`) are intentionally **excluded** — nothing
here runs security tooling.

## 0. Prerequisites
- Docker + Docker Compose.
- GPU for the `coherence_vllm` model server:
  - **NVIDIA (Linux, or Windows via WSL2):** install the NVIDIA Container Toolkit;
    on Windows use Docker Desktop with the WSL2 backend + GPU support. This is the
    path the bundled compose targets.
  - **Apple Silicon / AMD:** the `vllm/vllm-openai` image is CUDA-only, so don't
    start `coherence_vllm`. Instead run a local OpenAI-compatible server
    (Ollama / LM Studio / llama.cpp on Apple; ROCm vLLM on AMD) and point the pods
    at it (see step 4b).
- Python 3.11 if you want to run the self-tests outside Docker.

## 1. Secrets & config
```bash
cp .env.example .env         # set POSTGRES_PASSWORD_A/B/C, and VLLM_MODEL
./gen-ring-secrets.sh        # writes secrets/ring_*.key  (bash; use Git Bash/WSL on Windows)
```

## 2. (NVIDIA only) give the model server the GPU
In `docker-compose.sidecar.yml`, under `coherence_vllm:`, uncomment the
`deploy: resources: reservations: devices:` block (the NVIDIA stanza). Without it
the container starts CPU-only and will be far too slow.

## 3. Bring it up
```bash
# infra + model server first
docker compose -f docker-compose.sidecar.yml up -d postgres_a postgres_b postgres_c cairn-server coherence_vllm
# then the three pods
docker compose -f docker-compose.sidecar.yml up -d --build node_a node_b node_c
```
- Cairn dashboard: http://localhost:8000
- `coherence_vllm` pulls the model on first start (several GB) — give it a minute.

## 4b. Non-NVIDIA: use your own local model server
Skip `coherence_vllm`. Start your server (e.g. `ollama serve`, model exposed on
`:11434`), then set the pods' endpoint — edit the three `VLLM_ENDPOINT` values in
`docker-compose.sidecar.yml` to e.g. `http://host.docker.internal:11434/v1`
(Ollama) and bring up everything except `coherence_vllm`.

## 5. Verify (the phase self-tests)
From the repository root, in a venv with `pip install -r requirements-dev.txt`:
```bash
pytest                              # every component self-test
python scripts/check_isolation.py   # static isolation check of the compose file
python scripts/phase5_verify.py     # Phase 5 suite, including the runtime network proof
```

## 6. Phase 5 — the EmoMAS smoke test against your GPU
Once `coherence_vllm` (or your local server) answers, the model path can run:
```bash
cd emomas
python experiments/run_all_datasets.py \
    --model_type bayesian --dataset_type debt \
    --scenarios 1 --iterations 1 --max_dialog_len 4
```
If EmoMAS expects an OpenAI-style client, point it at the local endpoint
(`VLLM_ENDPOINT` / the `vllm:` model route in `llm/llm_wrapper.py`) rather than
`OPENAI_API_KEY`.

## Notes
- `ring_pb2.py` is pre-compiled and included, so you don't need `protoc`.
- `secrets/`, `.env`, and `mem_banks/*` are gitignored; regenerate secrets on each
  machine with `gen-ring-secrets.sh`.
