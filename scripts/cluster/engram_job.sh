#!/usr/bin/env bash
#$ -S /bin/bash
#$ -j y
#$ -notify
# One SGE job = the whole Engram stack on one node + one or more local.sh steps.
#
# Submit from the repo root (engram_new_atul/engram) on the login node:
#   qsub -wd "$PWD" -N <job name> -o <log file> -pe smp 4 -l tmem=4G,h_rt=02:00:00,s_rt=01:55:00 \
#        scripts/cluster/engram_job.sh <stack name> <step> [:: <step> ...]
# Each <step> is a local.sh command with its arguments, for example
#   bench --ingest-only --tenant-run tinycl --start-conv 0 --limit-convs 2 :: \
#   bench --reuse-tenant "locomo-tinycl-c{conv}" --official-format --questions benchmarks/probes/model_check.txt
#
# What the job does:
#   1. starts PostgreSQL, Neo4j, Redis and Temporal (scripts/cluster/services.sh) with
#      their data in <workspace>/stacks/<stack name> (kept after the job, so the
#      next job with the same stack name finds the same memories);
#   2. applies the schema migrations and Neo4j indexes (local.sh migrate + init; needed
#      on a new stack, harmless to repeat), starts Engram's API, Temporal worker and
#      dispatcher and waits until the API is healthy;
#   3. runs the steps in order and stops at the first one that fails;
#   4. stops everything (also when the job is cancelled or hits s_rt), so the
#      databases shut down cleanly.
# Logs of every process: <workspace>/stacks/<stack name>/logs/ (one folder per job id);
# memory/load every minute: resources.log there.
set -euo pipefail

stack_name="${1:?usage: engram_job.sh <stack name> <step> [:: <step> ...]}"
shift
[ $# -gt 0 ] || { echo "no steps given" >&2; exit 2; }

# SGE runs a copy of this script, so find the repo from the job's working folder (-wd).
repo_root="$PWD"
[ -x "$repo_root/scripts/local.sh" ] || { echo "start the job with -wd <repo root> (engram_new_atul/engram)" >&2; exit 2; }
workspace="$(cd "$repo_root/../.." && pwd)"
export ENGRAM_STACK_DIR="$workspace/stacks/$stack_name"
job_logs="$ENGRAM_STACK_DIR/logs/job-${JOB_ID:-local}"
run_dir="$ENGRAM_STACK_DIR/run"
mkdir -p "$job_logs" "$run_dir"
svc="$repo_root/scripts/cluster/services.sh"
api_url="${ENGRAM_BASE_URL:-http://127.0.0.1:8001}"

echo "== job ${JOB_ID:-local} on $(hostname), $(date '+%Y-%m-%d %H:%M:%S %Z'); stack $ENGRAM_STACK_DIR"
echo "== git $(git -C "$repo_root" rev-parse --short HEAD) ($(git -C "$repo_root" rev-parse --abbrev-ref HEAD))"

engram_pids=()
step_pid=""
stop_all() {
    trap - EXIT INT TERM USR1 USR2
    local pid i
    if [ -n "$step_pid" ] && kill -0 "$step_pid" 2>/dev/null; then
        echo "== stopping the running step"
        kill -TERM "$step_pid" 2>/dev/null || true
        for ((i = 0; i < 30; i++)); do kill -0 "$step_pid" 2>/dev/null || break; sleep 1; done
        kill -KILL "$step_pid" 2>/dev/null || true
    fi
    echo "== stopping Engram processes ($(date '+%H:%M:%S'))"
    for pid in "${engram_pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${engram_pids[@]}"; do
        for ((i = 0; i < 60; i++)); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
        kill -KILL "$pid" 2>/dev/null || true
    done
    [ -n "${sampler_pid:-}" ] && kill "$sampler_pid" 2>/dev/null || true
    echo "== stopping services"
    "$svc" stop || true
    echo "== job finished $(date '+%Y-%m-%d %H:%M:%S %Z')"
}
trap stop_all EXIT
# Cancelled (qdel; -notify gives a warning signal first), or the soft time
# limit s_rt reached (SIGUSR1): stop cleanly.
trap 'echo "== signal received, stopping"; exit 143' INT TERM USR1 USR2

# Memory and load every minute (sizing for later jobs).
(
    while true; do
        rss_mb="$(ps -u "$(id -un)" -o rss= | awk '{s += $1} END {printf "%.0f", s / 1024}')"
        echo "$(date '+%H:%M:%S') rss_mb=$rss_mb load=$(cut -d' ' -f1-3 /proc/loadavg)"
        sleep 60
    done
) >> "$job_logs/resources.log" 2>&1 &
sampler_pid=$!

"$svc" start

cd "$repo_root"
# Schema migrations and Neo4j indexes: needed on a new stack, harmless to repeat.
echo "== migrate + init"
./scripts/local.sh migrate > "$job_logs/migrate.log" 2>&1 || { tail -n 30 "$job_logs/migrate.log" >&2; exit 1; }
./scripts/local.sh init > "$job_logs/init.log" 2>&1 || { tail -n 30 "$job_logs/init.log" >&2; exit 1; }
grep -E "ping|OK" "$job_logs/init.log" || true

for proc in api worker dispatcher; do
    ./scripts/local.sh "$proc" > "$job_logs/$proc.log" 2>&1 &
    engram_pids+=("$!")
done

echo "== waiting for the Engram API ($api_url)"
for ((i = 0; i < 600; i += 5)); do
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$api_url/api/v1/health" || true)"
    [ "$code" = "200" ] && { echo "  API healthy after ${i}s"; break; }
    for pid in "${engram_pids[@]}"; do
        kill -0 "$pid" 2>/dev/null || { echo "an Engram process died; see $job_logs" >&2; tail -n 30 "$job_logs"/*.log >&2; exit 1; }
    done
    sleep 5
done
[ "$code" = "200" ] || { echo "API not healthy after 600 s; see $job_logs" >&2; exit 1; }

# Run the steps: words up to each "::" form one local.sh command.
step=()
run_step() {
    [ ${#step[@]} -gt 0 ] || return 0
    echo "== step: local.sh ${step[*]}  ($(date '+%H:%M:%S'))"
    # In the background + wait, so a stop signal is handled at once, not after the step.
    ./scripts/local.sh "${step[@]}" &
    step_pid=$!
    wait "$step_pid"
    step_pid=""
    echo "== step done ($(date '+%H:%M:%S'))"
    step=()
}
for word in "$@"; do
    if [ "$word" = "::" ]; then run_step; else step+=("$word"); fi
done
run_step
echo "== all steps done"
