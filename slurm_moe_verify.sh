#!/bin/bash
#SBATCH --job-name=q4-moe-verify
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=none
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-%j-moeverify.out
#SBATCH --error=logs/slurm-%j-moeverify.err

set -uo pipefail
cd "$HOME/q4main"
echo "git_sha=$(git rev-parse HEAD)"
export TMPDIR="$HOME/q4tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source tools/activate_q4math.sh
echo "=== CPU DIFF (indirect kernel) ==="
$Q4PY acceptance/math/test_moe_bf16_indirect_cpu.py
echo "diff_rc=$?"
echo "=== Z3 INDEX PROOF ==="
$Q4PY acceptance/math/z3_moe_indirect_proof.py
echo "z3_rc=$?"
echo "=== RESOURCE REPORT ==="
sacct -j $SLURM_JOB_ID --format=JobID,State,Elapsed,AllocCPUS,TotalCPU,MaxRSS,ExitCode -n
