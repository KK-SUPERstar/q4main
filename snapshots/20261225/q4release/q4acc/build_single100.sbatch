#!/bin/bash
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --gres=none
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:08:00
set -eu
export Q4HOME="$HOME" CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
export TMPDIR="$HOME/q4-single100-runs/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
git_sha=$(git rev-parse HEAD)
echo "git_sha=$git_sha"
test "$git_sha" = "$1"
src=ops/gfx936/lib/q4_single100.hip
git show "$git_sha:$src" > "$TMPDIR/op.hip"
git show "$git_sha:ops/gfx936/lib/q4_gemv_bf16_nt_splitk_fused.hip" > "$TMPDIR/q4_gemv_bf16_nt_splitk_fused.hip"
git show "$git_sha:ops/gfx936/lib/q4_moe_bf16_grouped_indirect.hip" > "$TMPDIR/moe.hip"
# shellcheck disable=SC1091
source tools/activate_q4env.sh
set -eu
export HIP_PATH="$Q4DTK" ROCM_PATH="$Q4DTK"
export PATH="$Q4DTK/bin:$Q4DTK/aillvm/bin:$PATH"
cd "$TMPDIR"
"$Q4DTK/bin/hipcc" --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared -o libq4single100.so op.hip
nm -D libq4single100.so | grep ' T q4_'
"$Q4DTK/bin/hipcc" --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared -o libq4moe_bf16.so moe.hip
nm -D libq4moe_bf16.so | grep ' T q4_moe_candidate_abi_version$'
sha256sum op.hip q4_gemv_bf16_nt_splitk_fused.hip libq4single100.so > SHA256SUMS
sha256sum moe.hip libq4moe_bf16.so > MOE_SHA256SUMS
cat SHA256SUMS
