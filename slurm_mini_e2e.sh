#!/bin/bash
#SBATCH --job-name=q4-mini-e2e
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=none
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm-%j-minie2e.out
#SBATCH --error=logs/slurm-%j-minie2e.err

set -uo pipefail
cd "$HOME/q4main"
echo "git_sha=$(git rev-parse HEAD)"
export TMPDIR="$HOME/q4tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
source tools/activate_q4math.sh
echo "=== 1. checkpoint gen ==="
$Q4PY acceptance/math/mini_checkpoint_gen.py
echo "ckpt_rc=$?"
echo "=== 2. mini e2e numerical ==="
$Q4PY acceptance/math/mini_e2e_numerical.py
echo "e2e_rc=$?"
sacct -j $SLURM_JOB_ID --format=JobID,State,Elapsed,MaxRSS,ExitCode -n
