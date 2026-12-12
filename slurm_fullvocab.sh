#!/bin/bash
#SBATCH --job-name=q4-fullvocab-e2e
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=none
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm-%j-fullvocab.out
#SBATCH --error=logs/slurm-%j-fullvocab.err

set -uo pipefail
cd "$HOME/q4main"
echo "git_sha=$(git rev-parse HEAD)"
export TMPDIR="$HOME/q4tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
source tools/activate_q4math.sh
$Q4PY acceptance/math/fullvocab_e2e.py
echo "fullvocab_rc=$?"
sacct -j $SLURM_JOB_ID --format=JobID,State,Elapsed,MaxRSS,ExitCode -n
