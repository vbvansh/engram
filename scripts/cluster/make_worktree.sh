#!/usr/bin/env bash
# Check out an older commit of this repo next to it, ready for cluster jobs:
#   scripts/cluster/make_worktree.sh <commit>    ->  <workspace>/worktrees/<commit>/
#
# Used to re-create stores with the code that made them on the laptop (base1 =
# bc91670, dates1 = 213d2f7). The worktree is a read-only checkout of that commit
# (git worktree: no change to git config, branches or remotes) plus, as untracked
# files, today's scripts/local.sh and scripts/cluster/ (so jobs start the same way)
# and a link .env.local -> the main repo's .env.local (no copy of the secrets).
# Jobs then run from it: cd <worktree>; qsub -wd "$PWD" ... scripts/cluster/engram_job.sh ...
# Engram's code, config.local.yaml and benchmark scripts are the old commit's.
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

echo "worktree $wt at $short ($(git -C "$wt" log -1 --format='%ad %s' --date=short | cut -c1-80))"
echo "untracked additions: $(git -C "$wt" status --porcelain | wc -l) (local.sh, scripts/cluster/, .env.local link)"
