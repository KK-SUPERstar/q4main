#!/bin/bash
#SBATCH --job-name=q4-p3-offline
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --gres=none
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/p3-%j.log
#SBATCH --error=/public/home/ac9nhstknb/q4main/acceptance/reports/p3-%j.log

# P3: offline compile + instruction/ABI audit of every gfx906 source for gfx936.
#
# Compilation is CPU work and belongs in the queue, so all candidates go through
# one submission rather than one job per operator. No accelerator is requested
# and no device is opened; nothing here needs the [REDACTED_PORT] container.

set -o pipefail

REPO=/public/home/ac9nhstknb/q4main
PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
REPORT="$REPO/acceptance/reports"
JOB="${SLURM_JOB_ID:-manual}"
export Q4DTK=/public/software/compiler/dtk-26.04

mkdir -p "$REPORT"
WORK="${TMPDIR:-/tmp}/q4-offline-$JOB"
rm -rf "$WORK"; mkdir -p "$WORK"

echo "[$(date +%H:%M:%S)] job=$JOB host=$(hostname) cpus=$SLURM_CPUS_PER_TASK"
echo "[$(date +%H:%M:%S)] dtk=$Q4DTK clang=$($Q4DTK/llvm/bin/clang++ --version | head -1)"

start=$(date +%s)
"$PY" "$REPO/acceptance/gpu_offline/offline_audit.py" "$WORK" \
    > "$REPORT/p3-$JOB.json" 2> "$REPORT/p3-$JOB.summary.txt"
rc=$?
end=$(date +%s)

echo "[$(date +%H:%M:%S)] rc=$rc elapsed=$((end-start))s"
cat "$REPORT/p3-$JOB.summary.txt"
echo "[$(date +%H:%M:%S)] json: $REPORT/p3-$JOB.json"

rm -rf "$WORK"
exit $rc
