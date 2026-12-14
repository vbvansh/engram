#!/usr/bin/env bash
#$ -S /bin/bash
#$ -j y
#$ -notify
# One SGE job (or one task of an array job) = the whole Engram stack on one node
# + one or more local.sh steps.
#
# Submit from the code folder (the repo root engram_new_atul/engram, or a worktree
# of an older commit made by make_worktree.sh) on the login node:
#   qsub -wd "$PWD" -N <job name> -o <log folder>/ -pe smp 2 -l tmem=5G,h_rt=02:00:00,s_rt=01:50:00 \
#        scripts/cluster/engram_job.sh <stack name> <step> [:: <step> ...]
# Each <step> is a local.sh command with its arguments. Array jobs (qsub -t 1-10):
# "{i}" in the stack name and in the steps becomes the task number minus 1, i.e.
# the LoCoMo conversation index (task 1 = conv 0 = conv-26). Example, one store
# with one conversation per task:
#   qsub -t 1-10 -tc 5 ... scripts/cluster/engram_job.sh ctx1cl-c{i} \
#        bench --ingest-only --tenant-run ctx1cl --start-conv {i} --limit-convs 1 --out <results>/task-{i}
# Stack name "-" = no stack: only run the steps (e.g. score, which needs no services).
#
# What the job does:
#   1. picks a free block of 50 ports on this node (so several of our jobs can share
#      a machine) and writes a config with those addresses;
#   2. starts PostgreSQL, Neo4j, Redis and Temporal (scripts/cluster/services.sh) with
#      their data in <workspace>/stacks/<stack name> (kept after the job, so the
#      next job with the same stack name finds the same memories);
#   3. applies the schema migrations and Neo4j indexes (local.sh migrate + init; needed
#      on a new stack, harmless to repeat), starts Engram's API, Temporal worker and
#      dispatcher and waits until the API is healthy;
#   4. runs the steps in order and stops at the first one that fails;
#   5. stops everything (also when the job is cancelled or hits s_rt), so the
#      databases shut down cleanly.
# Logs of every process: <workspace>/stacks/<stack name>/logs/job-<job id>[.<task>]/;
# memory/load every minute: resources.log there.
# Test without starting anything: ENGRAM_JOB_DRY_RUN=1 [SGE_TASK_ID=n] bash engram_job.sh ...
set -euo pipefail

stack_name="${1:?usage: engram_job.sh <stack name | -> <step> [:: <step> ...]}"
shift
[ $# -gt 0 ] || { echo "no steps given" >&2; exit 2; }

# SGE runs a copy of this script, so find the code from the job's working folder (-wd).
repo_root="$PWD"
[ -x "$repo_root/scripts/local.sh" ] || { echo "start the job with -wd <code folder> (repo root or worktree)" >&2; exit 2; }
workspace="$(cd "$repo_root/../.." && pwd)"
dry_run="${ENGRAM_JOB_DRY_RUN:-0}"

# Array task -> conversation index {i}.
task="${SGE_TASK_ID:-}"
[ "$task" = "undefined" ] && task=""
if [ -n "$task" ]; then
    idx=$((task - 1))
    stack_name="${stack_name//\{i\}/$idx}"
    steps=()
    for word in "$@"; do steps+=("${word//\{i\}/$idx}"); done
    set -- "${steps[@]}"
fi
job_tag="${JOB_ID:-local}${task:+.$task}"

echo "== job $job_tag on $(hostname), $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "== code $repo_root: git $(git -C "$repo_root" rev-parse --short HEAD) ($(git -C "$repo_root" rev-parse --abbrev-ref HEAD))"

# Run the steps: words up to each "::" form one local.sh command.
step=()
step_pid=""
run_step() {
    [ ${#step[@]} -gt 0 ] || return 0
    echo "== step: local.sh ${step[*]}  ($(date '+%H:%M:%S'))"
    if [ "$dry_run" = "1" ]; then step=(); return 0; fi
    # In the background + wait, so a stop signal is handled at once, not after the step.
    ./scripts/local.sh "${step[@]}" &
    step_pid=$!
    wait "$step_pid"
    step_pid=""
    echo "== step done ($(date '+%H:%M:%S'))"
    step=()
}
run_steps() {
    local word
    for word in "$@"; do
        if [ "$word" = "::" ]; then run_step; else step+=("$word"); fi
    done
    run_step
    echo "== all steps done"
}

cd "$repo_root"
if [ "$stack_name" = "-" ]; then
    echo "== no stack (steps only)"
    trap 'echo "== signal received, stopping"; [ -n "$step_pid" ] && kill -TERM "$step_pid" 2>/dev/null; exit 143' INT TERM USR1 USR2
    run_steps "$@"
    echo "== job finished $(date '+%Y-%m-%d %H:%M:%S %Z')"
    exit 0
fi

export ENGRAM_STACK_DIR="$workspace/stacks/$stack_name"
job_logs="$ENGRAM_STACK_DIR/logs/job-$job_tag"
svc="$repo_root/scripts/cluster/services.sh"
echo "== stack $ENGRAM_STACK_DIR"

# --- 1. A free block of 50 ports (20000-31999, below Linux's ephemeral range). ---
port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
offsets=(0 1 2 3 4 10 11 12 16 20 30 31 32 36)
seed=$(( (${JOB_ID:-0} * 7 + ${task:-0}) % 240 ))
base=""
for ((n = 0; n < 240; n++)); do
    b=$(( 20000 + 50 * ((seed + n) % 240) ))
    free=1
    for o in "${offsets[@]}"; do port_open $((b + o)) && { free=0; break; }; done
    [ "$free" = "1" ] && { base=$b; break; }
done
[ -n "$base" ] || { echo "no free port block on $(hostname)" >&2; exit 1; }
export ENGRAM_PG_PORT=$base ENGRAM_NEO4J_BOLT_PORT=$((base + 1)) ENGRAM_NEO4J_HTTP_PORT=$((base + 2))
export ENGRAM_REDIS_PORT=$((base + 3)) ENGRAM_LOCAL_API_PORT=$((base + 4))
export ENGRAM_TEMPORAL_PORT=$((base + 10)) ENGRAM_TEMPORAL_MEMBERSHIP_PORT=$((base + 30))
export ENGRAM_LOCAL_PG_PORT=$ENGRAM_PG_PORT
echo "== ports: postgres $ENGRAM_PG_PORT, neo4j $ENGRAM_NEO4J_BOLT_PORT/$ENGRAM_NEO4J_HTTP_PORT, redis $ENGRAM_REDIS_PORT, api $ENGRAM_LOCAL_API_PORT, temporal $ENGRAM_TEMPORAL_PORT (+1..+10), temporal membership $ENGRAM_TEMPORAL_MEMBERSHIP_PORT (+0..+6)"

# The code folder's own config.local.yaml with this job's addresses.
mkdir -p "$job_logs"
cfg="$job_logs/config.yaml"
sed -e "s#127\.0\.0\.1:7688#127.0.0.1:$ENGRAM_NEO4J_BOLT_PORT#" \
    -e "s#127\.0\.0\.1:7233#127.0.0.1:$ENGRAM_TEMPORAL_PORT#" \
    -e "s#127\.0\.0\.1:6380#127.0.0.1:$ENGRAM_REDIS_PORT#" \
    -e "s#^  port: 8001\$#  port: $ENGRAM_LOCAL_API_PORT#" \
    "$repo_root/config.local.yaml" > "$cfg"
for want in "127.0.0.1:$ENGRAM_NEO4J_BOLT_PORT" "127.0.0.1:$ENGRAM_TEMPORAL_PORT" \
            "127.0.0.1:$ENGRAM_REDIS_PORT" "port: $ENGRAM_LOCAL_API_PORT"; do
    grep -q "$want" "$cfg" || { echo "could not set '$want' in $cfg (config.local.yaml changed?)" >&2; exit 1; }
done
export ENGRAM_LOCAL_CONFIG="$cfg"
api_url="http://127.0.0.1:$ENGRAM_LOCAL_API_PORT"
echo "== config $cfg"

if [ "$dry_run" = "1" ]; then
    diff "$repo_root/config.local.yaml" "$cfg" || true
    run_steps "$@"
    echo "== dry run: nothing started"
    exit 0
fi

engram_pids=()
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

# --- 2. Services. ---
"$svc" start

# --- 3. Engram. Schema migrations and Neo4j indexes: needed on a new stack, harmless to repeat. ---
echo "== migrate + init"
./scripts/local.sh migrate > "$job_logs/migrate.log" 2>&1 || { tail -n 30 "$job_logs/migrate.log" >&2; exit 1; }
./scripts/local.sh init > "$job_logs/init.log" 2>&1 || { tail -n 30 "$job_logs/init.log" >&2; exit 1; }
grep -E "ping|OK" "$job_logs/init.log" || true

for proc in api worker dispatcher; do
    ./scripts/local.sh "$proc" > "$job_logs/$proc.log" 2>&1 &
    engram_pids+=("$!")
done

echo "== waiting for the Engram API ($api_url)"
code=""
for ((i = 0; i < 600; i += 5)); do
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$api_url/api/v1/health" || true)"
    [ "$code" = "200" ] && { echo "  API healthy after ${i}s"; break; }
    for pid in "${engram_pids[@]}"; do
        kill -0 "$pid" 2>/dev/null || { echo "an Engram process died; see $job_logs" >&2; tail -n 30 "$job_logs"/*.log >&2; exit 1; }
    done
    sleep 5
done
[ "$code" = "200" ] || { echo "API not healthy after 600 s; see $job_logs" >&2; exit 1; }

# --- 4. The steps. ---
run_steps "$@"
