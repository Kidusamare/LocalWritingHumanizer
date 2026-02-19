# Humanizer CLI (Offline, No-Cost, Docker-First)

## First 60 Seconds
Assumes Docker is installed, local Ollama is running on `http://127.0.0.1:11434`, and `qwen3:1.7b` is already pulled.

```bash
mkdir -p data && cp input.txt data/input.txt && docker compose build humanizer && docker run --rm --network host -v "$PWD":/app -w /app humanizer-humanizer iterative --input /app/data/input.txt --output /app/data/output_iterative.txt --report /app/data/report_iterative.json --chunk-report /app/data/chunk_report_iterative.json --engine hybrid --ollama-model qwen3:1.7b --ollama-endpoint http://127.0.0.1:11434 --chunk-size 1200 --max-attempts 4 --seed 42
```

## Purpose
`humanizer.py` rewrites AI-like text into more natural, readable prose while preserving meaning and factual details.

It produces:
- a rewritten `.txt` file,
- a JSON quality report with readability, variation, and preservation checks.

## Limitations
- This tool is for readability/authenticity improvement in human editing workflows.
- It is **not** a detector-evasion guarantee.
- Detector outputs are model-dependent and can be unreliable across domains.
- Always review outputs when facts, names, numbers, or compliance content matter.

## Features
- Offline rule-based rewriting (`--engine rules`).
- Optional local-model rewriting with Ollama (`--engine hybrid`).
- Automatic fallback to rules-only when Ollama is unavailable.
- Iterative chunk-clear mode with strict bounded retries (`iterative` command).
- Quality report with:
  - before/after text metrics,
  - numeric token preservation,
  - proper noun overlap,
  - warnings for drift/fallback conditions.
 ## Technical ability:
  - It supports chunk-aware processing, strict iterative retries with clear/fail criteria, automatic hybrid fallback safety, numeric/proper-noun preservation checks, and structured JSON diagnostics. Based on your testing, it is consistently scoring above 93% “human-written” on your detector benchmark.
## Setup (Docker-first)

### Prerequisites
- Docker and Docker Compose
- Optional for host-mode iterative runs: local Ollama at `http://127.0.0.1:11434`

### 1. Prepare input/output folder
```bash
mkdir -p data
```

### 2. Build image
```bash
docker compose build humanizer
```

### 3. Start Ollama service (needed for `--engine hybrid`)
```bash
docker compose up -d ollama
```

### 4. Pull a free local model
```bash
docker compose run --rm ollama ollama pull llama3.1:8b
```

### 5. Run single-pass rewrite
```bash
docker compose run --rm humanizer \
  --input /data/input.txt \
  --output /data/output.txt \
  --report /data/report.json \
  --engine hybrid \
  --mode authentic \
  --ollama-model llama3.1:8b \
  --max-chars 2500 \
  --seed 42
```

Use `--engine rules` to run fully offline with no model service.

### 6. Run iterative chunk-clear mode (strict retries)
```bash
docker run --rm --network host -v "$PWD":/app -w /app humanizer-humanizer \
  iterative \
  --input /app/data/input.txt \
  --output /app/data/output_iterative.txt \
  --report /app/data/report_iterative.json \
  --chunk-report /app/data/chunk_report_iterative.json \
  --engine hybrid \
  --ollama-model qwen3:1.7b \
  --ollama-endpoint http://127.0.0.1:11434 \
  --chunk-size 1200 \
  --max-attempts 4 \
  --seed 42
```

Strict clear criteria per chunk:
- no fallback warning,
- no drift warning,
- `numbers_preserved=true`,
- `proper_noun_overlap_ratio >= 0.90`.

If any chunk is unresolved after max attempts, the command exits with code `4`, writes reports, and does not write the final output text file.

## Local Python setup (optional fallback)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python humanizer.py --input input.txt --output output.txt --report report.json --engine rules
```

## Quickstart
```bash
cp input.txt data/input.txt
docker compose build humanizer
docker run --rm --network host -v "$PWD":/app -w /app humanizer-humanizer \
  iterative \
  --input /app/data/input.txt \
  --output /app/data/output_iterative.txt \
  --report /app/data/report_iterative.json \
  --chunk-report /app/data/chunk_report_iterative.json \
  --engine hybrid \
  --ollama-model qwen3:1.7b \
  --ollama-endpoint http://127.0.0.1:11434 \
  --chunk-size 1200 \
  --max-attempts 4 \
  --seed 42
```

## CLI reference
```bash
python humanizer.py --input <in.txt> --output <out.txt> --report <report.json> [options]
```

```bash
python humanizer.py iterative --input <in.txt> --output <out.txt> --report <report.json> --chunk-report <chunk_report.json> [options]
```

Options:
- `--engine`: `rules` or `hybrid` (default: `hybrid`)
- `--mode`: `light`, `authentic`, `aggressive` (default: `authentic`)
- `--ollama-model`: local model tag (default: `llama3.1:8b`)
- `--ollama-endpoint`: default `http://ollama:11434`
- `--max-chars`: chunk size cap (default: `2500`, minimum: `300`)
- `--seed`: deterministic rewrite seed
- `--timeout-seconds`: Ollama timeout (default: `45`)

Iterative options:
- `--chunk-report`: per-chunk metadata report path (`.json`)
- `--chunk-size`: iterative chunk size (default: `1200`, minimum: `300`)
- `--max-attempts`: iterative retry cap per chunk (`1..4`, default: `4`)
- iterative default model: `qwen3:1.7b`
- iterative default endpoint: `http://127.0.0.1:11434`

Exit codes:
- `0`: success
- `2`: bad args / missing input
- `3`: rewrite failure
- `4`: unresolved chunks remained after iterative retries

## Report schema
`report.json` includes:
- `input_path`, `output_path`
- `engine_requested`, `engine_used`
- `ollama_model`
- `stats_before`, `stats_after`
  - `word_count`
  - `sentence_count`
  - `avg_sentence_len`
  - `sentence_len_std`
  - `type_token_ratio`
  - `repeated_trigram_rate`
  - `flesch_reading_ease`
- `preservation_checks`
  - `numbers_preserved`
  - `proper_noun_overlap_ratio`
- `warnings`
- `timestamp_iso`

`chunk_report.json` (iterative mode) includes metadata only:
- `total_chunks`, `resolved_chunks`, `unresolved_chunks`
- `timestamp_iso`, `model`, `endpoint`
- `clear_thresholds`
- `chunks[]`:
  - `chunk_id`
  - `paragraph_index`
  - `chunk_index_in_paragraph`
  - `attempt_count`
  - `resolved`
  - `chosen_attempt_index`
  - `attempts[]`:
    - `attempt_index`
    - `mode`
    - `timeout_seconds`
    - `seed`
    - `engine_used`
    - `warnings`
    - `numbers_preserved`
    - `proper_noun_overlap_ratio`
    - `score`

## Troubleshooting
- `Ollama rewrite unavailable`: start Ollama (`docker compose up -d ollama`) and ensure model is pulled.
- Empty/weak rewrite in hybrid mode: try another local model tag or larger `--max-chars`.
- Numeric preservation warning: manually verify all numbers in output.

## Testing
Run tests in a container:
```bash
docker run --rm -v "$PWD":/app -w /app python:3.13-slim bash -lc "pip install -r requirements.txt && pytest -q"
```
