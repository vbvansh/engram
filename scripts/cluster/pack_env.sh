#!/usr/bin/env bash
#$ -S /bin/bash
#$ -j y
# Pack the Python environment folder <workspace>/envs/engram into ONE file,
# <workspace>/envs/engram.sqfs (read-only SquashFS image, same packages and versions),
# fetch the small Debian image envs/images/pybase.sif that scripts/cluster/envpython
# runs it in, and check that the image gives exactly the same results as the folder.
# The folder itself is not changed or deleted.
#
# Submit from the repo root on the login node (a job: packing reads ~54,000 files):
#   qsub -wd "$PWD" -N eg-packenv -o <log folder>/ -pe smp 4 -l tmem=2G,h_rt=01:00:00 \
#        scripts/cluster/pack_env.sh
set -euo pipefail

repo_root="$PWD"
[ -f "$repo_root/scripts/cluster/envpython" ] || { echo "start the job with -wd <repo root>" >&2; exit 2; }
workspace="$(cd "$repo_root/../.." && pwd)"
env_dir="$workspace/envs/engram"
img="$workspace/envs/engram.sqfs"
base="$workspace/envs/images/pybase.sif"
export PATH="$PATH:/usr/sbin"   # mksquashfs
export SINGULARITY_CACHEDIR="$workspace/envs/.cache/singularity"
export SINGULARITY_TMPDIR="${TMPDIR:-/tmp}"
export HF_HOME="$workspace/envs/.cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
[ -x "$env_dir/bin/python" ] || { echo "no environment folder $env_dir to pack" >&2; exit 1; }

echo "== job ${JOB_ID:-local} on $(hostname), $(date '+%F %T %Z')"

# 1. The base image: a small Debian (glibc), in which the environment's own Python runs.
if [ ! -s "$base" ]; then
    echo "== pulling docker://debian:12-slim -> $base"
    singularity pull "$base" docker://debian:12-slim
fi

# 2. The environment as one file (written next to it first, then swapped in).
echo "== packing $env_dir ($(find "$env_dir" -type f | wc -l) files)"
t0=$SECONDS
mksquashfs "$env_dir" "$img.new" -noappend -no-xattrs -processors "${NSLOTS:-2}" > "$TMPDIR/mksquashfs.log" 2>&1 \
    || { tail -n 20 "$TMPDIR/mksquashfs.log" >&2; rm -f "$img.new"; exit 1; }
mv -f "$img.new" "$img"
echo "  $img: $(du -h "$img" | cut -f1) in $((SECONDS - t0)) s"

# 3. Same results from the folder and from the image?
check='
import importlib.metadata as m, sys, time, hashlib
t = time.time()
import torch
from sentence_transformers import SentenceTransformer
import engram, temporalio, psycopg, neo4j, openai
imp = time.time() - t
names = ["torch", "sentence-transformers", "transformers", "temporalio", "psycopg", "neo4j", "openai", "numpy"]
print("python", sys.version.split()[0], "| " + ", ".join(f"{n} {m.version(n)}" for n in names))
print("engram from", engram.__file__)
model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
v = model.encode(["Caroline went to the LGBTQ support group on 7 May 2023.",
                  "Melanie painted a sunrise last year."], normalize_embeddings=True)
print("embedding sha256", hashlib.sha256(v.tobytes()).hexdigest()[:16], "| import time %.1f s" % imp)
'
echo "== folder environment"
"$env_dir/bin/python" -c "$check" 2> "$TMPDIR/folder.err" | tee "$TMPDIR/folder.txt" || tail -n 15 "$TMPDIR/folder.err"
echo "== image environment (scripts/cluster/envpython)"
"$repo_root/scripts/cluster/envpython" -c "$check" 2> "$TMPDIR/image.err" | tee "$TMPDIR/image.txt" || tail -n 15 "$TMPDIR/image.err"
if diff <(grep -v "import time" "$TMPDIR/folder.txt"; grep -o "embedding sha256 [0-9a-f]*" "$TMPDIR/folder.txt") \
        <(grep -v "import time" "$TMPDIR/image.txt"; grep -o "embedding sha256 [0-9a-f]*" "$TMPDIR/image.txt") > /dev/null \
   && [ -s "$TMPDIR/image.txt" ]; then
    echo "== CHECK PASSED: same Python, same packages, identical embeddings"
else
    echo "== CHECK FAILED: the image differs from the folder (see above)" >&2
    tail -n 15 "$TMPDIR/image.err" >&2
    exit 1
fi
echo "== job finished $(date '+%F %T %Z')"
