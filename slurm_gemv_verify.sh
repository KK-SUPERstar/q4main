#!/bin/bash
#SBATCH --job-name=q4-gemv-verify
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=none
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm-%j-gemvverify.out
#SBATCH --error=logs/slurm-%j-gemvverify.err

set -uo pipefail
cd "$HOME/q4main"
echo "git_sha=$(git rev-parse HEAD)"
export TMPDIR="$HOME/q4tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
source tools/activate_q4math.sh
$Q4PY acceptance/math/test_gemv_bf16_nt_cpu.py
echo "diff_rc=$?"
