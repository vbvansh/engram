# Running LongMemEval on Engram — team guide

This guide runs the **LongMemEval-S** benchmark (ICLR 2025) on our Engram
version and grades it with the benchmark's official judge. It works on Linux,
macOS and Windows. The same steps will later be used for Atul's version, so
both are measured in exactly the same way.

- Code: <https://github.com/vbvansh/engram> — use the tag **`lme-eval-v1`**
  (a fixed snapshot: the exact code and settings of our current LoCoMo reference).
- Contact: Vansh (questions, keys, sending results back).

> **Status, 28 December 2026: do not start a run with the tag `lme-eval-v1`.** Its
> storing/planning model `muse-spark-1.3-contributor` was retired by OpenCode (every
> call returns `410`), and its answer model `gpt-4.1-mini` shuts down on 14 January
> 2027. Ask Vansh which version and models to use instead.

## Rules that keep the comparison fair

1. Use the tag `lme-eval-v1`, unchanged (code **and** `config.local.yaml`).
2. Ask the questions listed in `benchmarks/probes/lme_sample70.txt` (70 questions:
   10 per question type + 10 extra "should be refused" questions). Atul's version
   gets the same list.
3. Same models for every version: storing/planning model
   `muse-spark-1.3-contributor` (OpenCode Zen Go), answer model
   `gpt-4.1-mini-2025-04-14` (OpenAI), official judge `gpt-4o-2024-08-06` (OpenAI).
   They are already set in `config.local.yaml` and the scripts.
4. **Deadline:** OpenAI shuts down `gpt-4o-2024-08-06` on **14 January 2027**.
   Grading (step 9) must be finished before then.

## What you need

- Docker with Compose v2 (`docker compose version`), git, Python 3.12, internet.
- About 8 GB of free RAM and 15 GB of disk (Docker images, Python packages,
  the 277 MB dataset). No GPU needed (embeddings run on CPU).
- Free local ports: 5433 (PostgreSQL), 7233 + 8080 (Temporal + its UI),
  7688 + 7475 (Neo4j), 6380 (Redis), 8001 (Engram API). All bind to 127.0.0.1.
- Two API keys:
  - **OpenCode Zen Go** key (storing/planning model). Prefer your own key: the
    plan has rolling 5-hour, weekly and monthly usage caps, and storing 70
    LongMemEval histories is about 17,000 message pairs per Engram version. If
    you use Vansh's key, agree on timing first (shared caps).
  - **OpenAI** key (answer model + judge). Cost is small: a few dollars per run.

Commands below are given for **Linux/macOS** (bash) and **Windows**
(PowerShell). Run everything from the repository folder.

## 1. Get the code

```bash
git clone https://github.com/vbvansh/engram.git
cd engram
git checkout lme-eval-v1
```

## 2. Python environment

Linux/macOS:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export ENGRAM_LOCAL_PYTHON="$PWD/.venv/bin/python"
chmod +x scripts/local.sh
```

Windows:
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:ENGRAM_LOCAL_PYTHON = "$PWD\.venv\Scripts\python.exe"
```

Set `ENGRAM_LOCAL_PYTHON` again in every new terminal (or add it to your
shell profile).

## 3. Secrets file

```bash
cp deploy/env.local.example .env.local      # Windows: copy deploy\env.local.example .env.local
```
Open `.env.local` and replace every value (instructions inside). Never commit
or share this file.

## 4. Embedding model (once)

The scripts run Hugging Face in offline mode, so download the embedding model
once:

```bash
ENGRAM_HF_ONLINE=1 python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
```
Windows: `$env:ENGRAM_HF_ONLINE="1"; python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"; Remove-Item Env:ENGRAM_HF_ONLINE`

## 5. Dataset

```bash
mkdir -p benchmarks/data/longmemeval
curl -L -o benchmarks/data/longmemeval/longmemeval_s_cleaned.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
```
Windows:
```powershell
New-Item -ItemType Directory -Force benchmarks\data\longmemeval | Out-Null
Invoke-WebRequest -OutFile benchmarks\data\longmemeval\longmemeval_s_cleaned.json `
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
```

## 6. Start the stack

In the commands below, `<run>` means `./scripts/local.sh` on Linux/macOS and
`.\scripts\local.ps1` on Windows.

```
<run> infra-up      # starts PostgreSQL, Temporal, Neo4j, Redis in Docker; wait ~1 minute
<run> infra-ps      # all containers should be "running" / "healthy"
<run> migrate       # creates the database tables
<run> init          # checks the services and creates the Neo4j indexes
<run> health        # all components ready
```

Then start Engram's three processes, **each in its own terminal** (on a Linux
server use `tmux` or `screen` so they keep running when you log out), and leave
them running for the whole evaluation:

```
<run> api           # terminal 1 — API on http://127.0.0.1:8001
<run> worker        # terminal 2 — stores messages (gate, fact extraction, graph copy)
<run> dispatcher    # terminal 3 — hands stored events to the worker
```

Check that everything works end to end:
```
<run> quota         # OpenCode usage caps
<run> smoke         # small store + question test; expect all checks to pass
```

## 7. Pilot: 6 questions (one per type)

```
<run> lme --per-type 1 --tenant-run pilot
```
Each question stores its own chat history (~245 message pairs) and then asks
the question. Expect "answered 6/6" at the end and no FAILED events. Note the
time per question and `<run> quota` before and after: this tells you how long
and how much quota the full run will take. (On a 7 GB laptop storing took
~34 minutes per question; most of that time is model calls, not CPU.)

## 8. The evaluation run: 70 questions

```
<run> lme --question-ids benchmarks/probes/lme_sample70.txt --tenant-run ours70
```
- Results go to `benchmarks/results/longmemeval-<timestamp>/`.
- If the run stops (reboot, network, quota), run **the same command** again.
  Engram recognises messages it already stored, so finished histories are not
  stored twice and the run quickly gets back to where it stopped; it asks all
  questions again and writes a new, complete results folder — send that one.
  After a provider outage add `--retry-failed`.
- If some answers in `rows.jsonl` read "The answer generator is temporarily
  unavailable" or "(query-error …)", ask just those again without storing:
  put their question ids in a file and run
  `<run> lme --question-ids failed.txt --tenant-run ours70 --skip-ingest`.

To split the questions over several machines or parallel runs (versions after the tag),
add `--chunk K --chunk-size 5`: run K takes the K-th group of 5 questions, counted from 0.
`benchmarks/probes/lme_all500.txt` lists all 500 questions; its first 70 (groups 0-13)
are the sample above, so a 70-question run can later be extended to all 500.

## 9. Official grading

```
<run> lme-score benchmarks/results/longmemeval-<timestamp>
```
This calls `gpt-4o-2024-08-06` with the benchmark's own prompts and prints the
accuracy per question type, the task-averaged accuracy, the overall accuracy
and the abstention accuracy.

## 10. Send the results back

Zip the whole folder `benchmarks/results/longmemeval-<timestamp>/` (it holds
`rows.jsonl`, `hypotheses.jsonl`, `hypotheses.jsonl.eval-results-gpt-4o`,
`scores.json`, `selected.txt`, `summary.json`) and send it to Vansh together with:
- the output of `git rev-parse HEAD`,
- the machine (OS, CPU, RAM), the time per question, the quota used,
- anything that went wrong.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `env file not found` | `.env.local` is missing in the repo folder (step 3). |
| HTTP 500 `api.api_key is required` | The process was started without the script; always use `<run> api` etc. |
| `Couldn't connect to localhost:7688`, storing stalls | Docker containers stopped (e.g. after a reboot): `<run> infra-up`. |
| Model download / "offline" error at start | Step 4 was skipped. |
| 429 `GoUsageLimitError` | OpenCode usage cap reached: `<run> quota`, wait for the reset, then resume (step 8). |
| A port is already in use | Stop the other service, or change the host ports in `docker-compose.local.yml` and the matching addresses in `config.local.yaml`. |
| Database password errors after editing `.env.local` | The databases keep their first passwords. Wipe the stack's data: `docker compose --env-file .env.local -f docker-compose.local.yml down -v`, then step 6 again. |

## Atul's version (later)

Atul's repository is a separate codebase. Our harness passes each question's
"Current Date" to Engram through a field that only our version has, so his
version needs a small evaluation adapter (input fields only, no memory logic
changed). Vansh will send that version with its own instructions. Run it in a
**separate folder** with the **same question list and models**, and only one
Engram stack at a time (both use the same ports; wipe the Docker data between
them with `docker compose … down -v`, after sending the results back).
