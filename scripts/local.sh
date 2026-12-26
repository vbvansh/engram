#!/usr/bin/env bash
# Local helper for the PostgreSQL-canonical architecture (Linux / macOS).
# Same commands as scripts/local.ps1 (Windows): loads .env.local into the
# environment, pins ENGRAM_CONFIG_PATH to config.local.yaml, runs one step.
#
# Usage (from the repo root):
#   ./scripts/local.sh infra-up | infra-ps | infra-down     # Docker services
#   ./scripts/local.sh migrate | init | health              # database setup / checks
#   ./scripts/local.sh api | worker | dispatcher            # each in its own terminal
#   ./scripts/local.sh smoke | isolation | quota | judge-test
#   ./scripts/local.sh bench <args>      # run_locomo.py
#   ./scripts/local.sh score <dir> ...   # score_locomo.py
#   ./scripts/local.sh redo <dirs> --out <file>   # questions still to re-ask (redo_list.py)
#   ./scripts/local.sh compare <a> <b>   # compare_runs.py
#   ./scripts/local.sh lme <args>        # run_longmemeval.py
#   ./scripts/local.sh lme-score <dir>   # official LongMemEval grading (gpt-4o)
#
# Overrides: ENGRAM_LOCAL_ENV_FILE (default .env.local), ENGRAM_LOCAL_PYTHON
# (default: the workspace venv <workspace>/envs/engram/bin/python, where
# <workspace> is two folders above this repo, e.g. Code/ or Code_Engram/;
# python3 when that venv does not exist), ENGRAM_HF_ONLINE=1 (allow Hugging
# Face downloads; needed until the embedding model is in the local cache).
# Per-job addresses (used by scripts/cluster/engram_job.sh so that several jobs
# can share one machine; unset = the laptop's fixed addresses):
#   ENGRAM_LOCAL_CONFIG    config file instead of config.local.yaml
#   ENGRAM_LOCAL_PG_PORT   PostgreSQL port written into ENGRAM_DATABASE_URL
#   ENGRAM_LOCAL_API_PORT  port of the Engram API (api command and ENGRAM_BASE_URL)
#   ENGRAM_LOCAL_PRELOAD_TORCH=1  worker: import PyTorch before its threads start
set -euo pipefail

cmd="${1:-}"
[ -n "$cmd" ] || { echo "usage: ./scripts/local.sh <command> [args]  (see the header)" >&2; exit 2; }
shift

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
env_file="${ENGRAM_LOCAL_ENV_FILE:-$repo_root/.env.local}"
[ -f "$env_file" ] || { echo "env file not found: $env_file" >&2; exit 1; }

# Trim leading and trailing whitespace (spaces, tabs, a Windows \r).
trim() {
    local s="$1"
    s="${s#"${s%%[![:space:]]*}"}"
    s="${s%"${s##*[![:space:]]}"}"
    printf '%s' "$s"
}

# Load KEY=value lines literally (no shell expansion of $ or quotes in values),
# trimmed like local.ps1 does.
while IFS= read -r line || [ -n "$line" ]; do
    line="$(trim "$line")"
    case "$line" in ''|'#'*) continue ;; esac
    [[ "$line" == *=* ]] || continue
    key="$(trim "${line%%=*}")"; value="$(trim "${line#*=}")"
    [ -n "$key" ] || continue
    export "$key=$value"
done < "$env_file"

export ENGRAM_CONFIG_PATH="${ENGRAM_LOCAL_CONFIG:-$repo_root/config.local.yaml}"
if [ -n "${ENGRAM_LOCAL_PG_PORT:-}" ] && [ -n "${ENGRAM_DATABASE_URL:-}" ]; then
    ENGRAM_DATABASE_URL="$(printf '%s' "$ENGRAM_DATABASE_URL" \
        | sed -E "s#@(127\.0\.0\.1|localhost):[0-9]+/#@127.0.0.1:${ENGRAM_LOCAL_PG_PORT}/#")"
    export ENGRAM_DATABASE_URL
fi
api_port="${ENGRAM_LOCAL_API_PORT:-8001}"
[ -n "${ENGRAM_LOCAL_API_PORT:-}" ] && export ENGRAM_BASE_URL="http://127.0.0.1:$api_port"
export ENGRAM_LOG_FORMAT="plain"
if [ "${ENGRAM_HF_ONLINE:-0}" != "1" ]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
# Embedding-model cache: the workspace's own one when it exists (the cluster
# keeps it in <workspace>/envs/.cache/huggingface, see scripts/cluster/build_env.sh);
# otherwise Hugging Face's default (~/.cache/huggingface).
workspace_hf="$(cd "$repo_root/../.." && pwd)/envs/.cache/huggingface"
if [ -z "${HF_HOME:-}" ] && [ -d "$workspace_hf" ]; then
    export HF_HOME="$workspace_hf"
fi
# Default interpreter: the workspace venv (like local.ps1's Code\.engram_new;
# the system python3 may be too old, e.g. 3.6 on the UCL cluster), else the same
# venv packed into one file (envs/engram.sqfs, run by scripts/cluster/envpython).
workspace_dir="$(cd "$repo_root/../.." && pwd)"
workspace_python="$workspace_dir/envs/engram/bin/python"
if [ -n "${ENGRAM_LOCAL_PYTHON:-}" ]; then
    python="$ENGRAM_LOCAL_PYTHON"
elif [ -x "$workspace_python" ]; then
    python="$workspace_python"
elif [ -s "$workspace_dir/envs/engram.sqfs" ] && [ -x "$repo_root/scripts/cluster/envpython" ]; then
    python="$repo_root/scripts/cluster/envpython"
else
    python="python3"
fi
compose=(docker compose --env-file "$env_file" -f docker-compose.local.yml)

case "$cmd" in
    infra-up)   "${compose[@]}" up -d; "${compose[@]}" ps -a ;;
    infra-ps)   "${compose[@]}" ps -a ;;
    infra-down) "${compose[@]}" down ;;
    migrate)    exec "$python" -m engram.cli migrate ;;
    init)       exec "$python" -m engram.cli init ;;
    health)     exec "$python" -m engram.cli health ;;
    api)        exec "$python" -m uvicorn engram.api.app:app --host 127.0.0.1 --port "$api_port" ;;
    worker)
        if [ "${ENGRAM_LOCAL_PRELOAD_TORCH:-0}" = "1" ]; then
            # Import PyTorch (via sentence-transformers) in the main thread before the
            # worker starts its activity threads; several threads importing it at the
            # same moment can leave it half-loaded ("partially initialized module 'torch'").
            exec "$python" -c 'import sys, runpy
from sentence_transformers import SentenceTransformer  # noqa: F401
sys.argv = ["engram.temporal.worker", "--queue", "all"]
runpy.run_module("engram.temporal.worker", run_name="__main__", alter_sys=True)'
        fi
        exec "$python" -m engram.temporal.worker --queue all ;;
    dispatcher) exec "$python" -m engram.temporal.dispatcher ;;
    smoke)      exec "$python" benchmarks/smoke_canonical.py ;;
    isolation)  exec "$python" benchmarks/diag_isolation.py ;;
    quota)      exec "$python" benchmarks/check_quota.py "$@" ;;
    judge-test) exec "$python" benchmarks/judge.py ;;
    bench)      exec "$python" benchmarks/run_locomo.py "$@" ;;
    merge)      exec "$python" benchmarks/merge_results.py "$@" ;;
    redo)       exec "$python" benchmarks/redo_list.py "$@" ;;
    score)      exec "$python" benchmarks/score_locomo.py "$@" ;;
    compare)    exec "$python" benchmarks/compare_runs.py "$@" ;;
    lme)        exec "$python" benchmarks/run_longmemeval.py "$@" ;;
    lme-score)  exec "$python" benchmarks/score_longmemeval.py "$@" ;;
    *) echo "unknown command: $cmd (see the header)" >&2; exit 2 ;;
esac
