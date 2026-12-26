#!/usr/bin/env bash
# Quick check that Engram runs on a cluster node: start the 4 services in a
# throwaway folder on the node's local disk, run Engram's migrate / init / health
# against them and the unit tests, then stop everything. Nothing is kept,
# no model is called.
#
# Run it inside an SGE job, never on the login node, e.g. from the repo root:
#   qrsh -now n -l tmem=8G,h_rt=00:20:00 bash scripts/cluster/check_stack.sh
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export ENGRAM_STACK_DIR="${TMPDIR:-/tmp}/engram-check-stack"
svc="$repo_root/scripts/cluster/services.sh"

trap 'echo "== stopping services"; "$svc" stop' EXIT
"$svc" start
"$svc" status

echo "== PostgreSQL encoding / collation (expect UTF8 / en_US.utf8, as in Docker):"
"$svc" sql "select current_setting('server_encoding') || ' / ' || datcollate from pg_database where datname = 'engram'"

cd "$repo_root"
for step in migrate init health; do
    echo "== local.sh $step"
    ./scripts/local.sh "$step"
done

# Unit tests, with the PostgreSQL ones on a throwaway database of this stack
# (they need ENGRAM_TEST_DATABASE_URL; the DSN is built from .env.local, never printed).
echo "== unit tests"
py="${ENGRAM_LOCAL_PYTHON:-$(cd "$repo_root/../.." && pwd)/envs/engram/bin/python}"
[ -x "$py" ] || py="$repo_root/scripts/cluster/envpython"   # the one-file environment
ENGRAM_SQL_DB=postgres "$svc" sql "create database engram_test owner engram_app" > /dev/null
test_url="$("$py" - "${ENGRAM_LOCAL_ENV_FILE:-$repo_root/.env.local}" <<'PY'
import sys
from urllib.parse import urlsplit, urlunsplit
for line in open(sys.argv[1], encoding="utf-8").read().splitlines():
    key, sep, value = line.strip().partition("=")
    if sep and key.strip() == "ENGRAM_DATABASE_URL":
        u = urlsplit(value.strip().strip('"').strip("'"))
        print(urlunsplit(u._replace(path="/engram_test")))
PY
)"
tests_rc=0
ENGRAM_TEST_DATABASE_URL="$test_url" HF_HUB_OFFLINE=1 \
    HF_HOME="$(cd "$repo_root/../.." && pwd)/envs/.cache/huggingface" \
    "$py" -m pytest tests/unit -q -p no:cacheprovider > "$ENGRAM_STACK_DIR/pytest.log" 2>&1 || tests_rc=$?
tail -n 15 "$ENGRAM_STACK_DIR/pytest.log"
[ "$tests_rc" -eq 0 ] && echo "== unit tests passed" || echo "== unit tests FAILED (exit $tests_rc)"

echo "== stack check finished on $(hostname)"
[ "$tests_rc" -eq 0 ]
