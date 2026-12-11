#!/bin/bash
# GQ 分层门禁 Slurm 调度（每层独立作业、独立超时、独立记录）
# 用法：sbatch gq_slurm_gate.sh <layer>   layer ∈ math interface state fault e2e
#SBATCH --job-name=gq-gate
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=none
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm-%j-gqgate-%A.out
#SBATCH --error=logs/slurm-%j-gqgate-%A.err

set -uo pipefail
cd "$HOME/q4main"
LAYER="$1"
export TMPDIR="$HOME/q4tmp/gq_gate_$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
echo "git_sha=$(git rev-parse HEAD)"
echo "layer=$LAYER"
source tools/activate_q4math.sh
$Q4PY tools/gq_gate.py --layer "$LAYER" > "$TMPDIR/result_$LAYER.json" 2> "$TMPDIR/stderr_$LAYER.txt"
echo "layer_rc=$?" >> "$TMPDIR/result_$LAYER.json"
cp "$TMPDIR/result_$LAYER.json" "acceptance/math/gate_result_$LAYER.json"
cp "$TMPDIR/stderr_$LAYER.txt" "acceptance/math/gate_stderr_$LAYER.txt"
echo "GATE_LAYER_${LAYER}_DONE"