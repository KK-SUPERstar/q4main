#!/bin/bash
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --gres=none
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:06:00
set -e
export Q4HOME="$HOME"
export TMPDIR="$HOME/q4-single100-runs/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
git_sha=$(git rev-parse HEAD)
echo "git_sha=$git_sha"
test "$git_sha" = "$1"
# shellcheck disable=SC1091
source tools/activate_q4env.sh
set -eu
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TRITON_CACHE_DIR="$TMPDIR/cache"
export TRITON_HIP_CLANG_PATH="$Q4DTK/aillvm/bin/clang"
export TRITON_HIP_LLD_PATH="$Q4DTK/aillvm/bin/ld.lld"
export PYTHONDONTWRITEBYTECODE=1
# This account has no q4sandbox. Use the cluster-provided loader only
# for this compiler process, never for the server or the submission shell.
glibc=/public/software/mathlib/glibc-2.34/lib
cxx=/public/software/compiler/gcc-13.3.0/lib64
export FLAGTREE_BACKEND=hcu
loader="$TMPDIR/ld-linux-x86-64.so.2"
cp "$glibc/ld-linux-x86-64.so.2" "$loader"
# The cluster's loader contains DT_RPATH, which fails its startup assertion.
# Never touch the system loader. Only strip the CPU job's temporary copy.
if readelf -d "$loader" | grep -q '(RPATH)'; then
    "${PATCHELF:-$HOME/q4-single100-runs/patchelf}" --remove-rpath "$loader"
fi
"$loader" --library-path "$glibc:$cxx:$(dirname "$Q4PY")/../lib:$LD_LIBRARY_PATH:/usr/lib64:/lib64" \
    "$Q4PY" -S tools/q4acc/offline_qsa.py
