#!/usr/bin/env bash
# Check out an older commit of this repo next to it, ready for cluster jobs:
#   scripts/cluster/make_worktree.sh <commit>    ->  <workspace>/worktrees/<commit>/
#
# Used to re-create stores with the code that made them on the laptop (base1 =
# bc91670, dates1 = 213d2f7). The worktree is a read-only checkout of that commit
# (git worktree: no change to git config, branches or remotes) plus, as untracked
# files, today's scripts/local.sh (replacing the commit's own, if it has one) and
# scripts/cluster/ (so jobs start the same way)
# and a link .env.local -> the main repo's .env.local (no copy of the secrets).
# Jobs then run from it: cd <worktree>; qsub -wd "$PWD" ... scripts/cluster/engram_job.sh ...
# Engram's code, config.local.yaml and benchmark scripts are the old commit's, with
# one patch to the benchmark script's waiting rule (so runs record git_dirty=True):
# its stall limit 600 s -> 1800 s, as in today's harness since c8e67a3. Storing a
# big conversation first gates every message, so nothing is written for ~10 min and
# the old 600 s limit gave up on 6 of 9 base1cl conversations (job 8040197, 2026-12-15).
# The patch changes only how long the script waits, not how Engram stores or answers.
# Light work (git + copies): fine on the login node. Re-running refreshes the copied scripts.
set -euo pipefail

commit="${1:?usage: make_worktree.sh <commit>}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
workspace="$(cd "$repo_root/../.." && pwd)"
short="$(git -C "$repo_root" rev-parse --short "$commit^{commit}")"
wt="$workspace/worktrees/$short"

if [ ! -d "$wt" ]; then
    mkdir -p "$workspace/worktrees"
    git -C "$repo_root" worktree add --detach "$wt" "$short"
fi
[ "$(git -C "$wt" rev-parse --short HEAD)" = "$short" ] || { echo "$wt is not at $short" >&2; exit 1; }

cp "$repo_root/scripts/local.sh" "$wt/scripts/local.sh"
chmod +x "$wt/scripts/local.sh"
mkdir -p "$wt/scripts/cluster"
cp "$repo_root"/scripts/cluster/*.sh "$wt/scripts/cluster/"
chmod +x "$wt"/scripts/cluster/*.sh
ln -sfn "$repo_root/.env.local" "$wt/.env.local"

# Harness waiting-rule patch (see the header).
client="$wt/benchmarks/engram_client.py"
if grep -q "stall_timeout_s: float = 600.0" "$client"; then
    sed -i 's/stall_timeout_s: float = 600\.0/stall_timeout_s: float = 1800.0/' "$client"
fi
grep -q "stall_timeout_s: float = 1800.0" "$client" \
    || { echo "could not set the stall limit in $client" >&2; exit 1; }
if git -C "$wt" diff --quiet -- benchmarks/engram_client.py; then
    echo "benchmarks/engram_client.py: stall limit already 1800 s (unchanged)"
else
    echo "patched: benchmarks/engram_client.py stall limit 600 -> 1800 s"
fi

echo "worktree $wt at $short ($(git -C "$wt" log -1 --format='%ad %s' --date=short | cut -c1-80))"
echo "untracked additions: $(git -C "$wt" status --porcelain | wc -l) (local.sh, scripts/cluster/, .env.local link)"
