#!/bin/bash
#SBATCH --job-name=q4-fault-inject
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=none
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm-%j-faultinject.out
#SBATCH --error=logs/slurm-%j-faultinject.err

set -uo pipefail
cd "$HOME/q4main"
echo "git_sha=$(git rev-parse HEAD)"
export TMPDIR="$HOME/q4tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
source tools/activate_q4env.sh
$Q4PY acceptance/math/fault_injection_tests.py
echo "fault_rc=$?"
