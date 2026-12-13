#!/usr/bin/env bash
# Download the backing-service images of docker-compose.local.yml as Singularity
# images (the UCL cluster has Singularity, not Docker).
#
# Writes <workspace>/envs/images/<name>.sif (workspace = two folders above this
# repo, e.g. Code_Engram/); the Singularity cache stays in <workspace>/envs/.cache.
# Same image versions as the laptop's Docker stack. Existing .sif files are kept.
#
# Run it inside an SGE job, never on the login node, e.g. from the repo root:
#   qrsh -now n -l tmem=8G,h_rt=01:00:00 bash scripts/cluster/pull_images.sh
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
workspace="$(cd "$repo_root/../.." && pwd)"
out="$workspace/envs/images"
export SINGULARITY_CACHEDIR="$workspace/envs/.cache/singularity"
# Building the image needs scratch space: use the job's local disk.
export SINGULARITY_TMPDIR="${TMPDIR:-/tmp}"
# Singularity needs mksquashfs to build .sif files; on the cluster it is in
# /usr/sbin, which is not on users' PATH.
export PATH="$PATH:/usr/sbin"
mkdir -p "$out" "$SINGULARITY_CACHEDIR"

# name  docker image (versions as in docker-compose.local.yml)
images=(
    "postgres            docker://postgres:16.6-alpine"
    "neo4j               docker://neo4j:5.24-community"
    "redis               docker://redis:7-alpine"
    "temporal-server     docker://temporalio/server:1.30.4.1"
    "temporal-admin      docker://temporalio/admin-tools:1.30.6"
)

echo "== host $(hostname), $(singularity --version)"
for entry in "${images[@]}"; do
    read -r name ref <<< "$entry"
    sif="$out/$name.sif"
    if [ -s "$sif" ]; then
        echo "== $name: already there ($sif)"
        continue
    fi
    echo "== $name: pulling $ref"
    singularity pull --name "$sif" "$ref"
done
ls -lh "$out"
echo "== done"
