#!/usr/bin/env bash
# Build Engram's Python environment on the UCL CS cluster (CentOS 7, glibc 2.17).
#
# Creates <workspace>/envs/engram (workspace = two folders above this repo,
# e.g. Code_Engram/): conda-forge Python 3.12 (as on the laptop), CPU-only
# PyTorch, Engram installed editable with its dev extras, nltk for scoring.
# Every download cache stays inside <workspace>/envs/.cache, and the embedding
# model is cached there too, so jobs can run with Hugging Face offline.
#
# Run it inside an SGE job, never on the login node, e.g. from the repo root:
#   qrsh -now n -l tmem=8G,h_rt=01:00:00 bash scripts/cluster/build_env.sh
# Re-running is safe: an existing environment is updated, not rebuilt.
#
# Overrides: ENGRAM_ENV_DIR (default <workspace>/envs/engram),
#            MAMBA_EXE (default /share/apps/miniforge3_mamba/bin/mamba).
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
workspace="$(cd "$repo_root/../.." && pwd)"
env_dir="${ENGRAM_ENV_DIR:-$workspace/envs/engram}"
mamba="${MAMBA_EXE:-/share/apps/miniforge3_mamba/bin/mamba}"
cache="$workspace/envs/.cache"

export CONDA_PKGS_DIRS="$cache/conda-pkgs"
export PIP_CACHE_DIR="$cache/pip"
export HF_HOME="$cache/huggingface"
export PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$HF_HOME"

echo "== host $(hostname), $(ldd --version | head -1)"
echo "== repo $repo_root"
echo "== env  $env_dir"

# 1. Python 3.12 from conda-forge (its own copy, nothing shared with /share/apps).
if [ ! -x "$env_dir/bin/python" ]; then
    "$mamba" create -y -p "$env_dir" --override-channels -c conda-forge "python=3.12" pip
fi
py="$env_dir/bin/python"
"$py" -m pip install --upgrade pip
# --prefer-binary: take the newest version that has a ready-made wheel for this
# system rather than compiling a newer one from source (the newest numpy etc.
# only ship wheels for glibc 2.28, and gcc 4.8 here cannot build them).
pipi=("$py" -m pip install --prefer-binary)

# 2. CPU-only PyTorch (numpy first, from PyPI). The PyTorch index labels its
#    wheels plain "linux_x86_64", so pip cannot tell which glibc they need:
#    try the newest, and fall back to older versions until `import torch` works.
"${pipi[@]}" numpy
torch_ok() { "$py" -c 'import torch; torch.zeros(2) + 1' >/dev/null 2>&1; }
for spec in "torch" "torch<2.6" "torch<2.5"; do
    "${pipi[@]}" --index-url https://download.pytorch.org/whl/cpu "$spec"
    if torch_ok; then break; fi
    echo "== $spec does not run on this system; trying an older version"
done
torch_ok || { echo "no CPU PyTorch runs here" >&2; exit 1; }
# Pin it, so step 3 can never replace it with a CUDA build from PyPI.
torch_version="$("$py" -c 'import importlib.metadata as m; print(m.version("torch"))')"
constraints="$env_dir/constraints-torch.txt"
echo "torch==$torch_version" > "$constraints"

# 3. Engram (editable, so the repo's code is what runs) + dev extras + nltk.
"${pipi[@]}" -c "$constraints" -e "$repo_root[dev]" nltk

# 4. Cache the embedding model (gating.embedding_model_path, default BAAI/bge-small-en-v1.5;
#    config.local.yaml does not change it).
model="$("$py" -c 'from engram.config import GatingConfig as C; print(C().embedding_model_path)' 2>/dev/null \
         || echo BAAI/bge-small-en-v1.5)"
"$py" - "$model" <<'EOF'
import sys
from sentence_transformers import SentenceTransformer
m = SentenceTransformer(sys.argv[1], device="cpu")
v = m.encode(["Caroline went to the LGBTQ support group on 7 May 2023."], normalize_embeddings=True)
print(f"== embedding model {sys.argv[1]}: vector size {v.shape[1]}, norm {float((v[0] ** 2).sum()) ** 0.5:.4f}")
EOF

# 5. Record exactly what was installed.
"$py" -m pip freeze --exclude-editable > "$env_dir/pip-freeze.txt"
"$py" - <<'EOF'
import importlib.metadata as m, platform
names = ["torch", "sentence-transformers", "transformers", "temporalio", "psycopg", "psycopg-binary",
         "neo4j", "openai", "fastapi", "uvicorn", "redis", "alembic", "nltk", "numpy", "pytest"]
print("== python", platform.python_version())
for n in names:
    try:
        print(f"   {n:22} {m.version(n)}")
    except m.PackageNotFoundError:
        print(f"   {n:22} (not installed)")
EOF
echo "== done: $env_dir"
