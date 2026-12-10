#!/bin/bash
#SBATCH --job-name=q4-cpu-scale
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --gres=none
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/p2-scale-%j.log
#SBATCH --error=/public/home/ac9nhstknb/q4main/acceptance/reports/p2-scale-%j.log

# P2: what --cpus-per-task actually allocates, and what it is worth.
#
# Submit the same script at several sizes:
#   sbatch --cpus-per-task=4  acceptance/slurm/p2_cpu_scale.sbatch
#   sbatch --cpus-per-task=8  acceptance/slurm/p2_cpu_scale.sbatch
#   sbatch --cpus-per-task=16 acceptance/slurm/p2_cpu_scale.sbatch
#   sbatch --cpus-per-task=32 acceptance/slurm/p2_cpu_scale.sbatch
#
# No accelerator is requested and none is touched.

set -o pipefail

REPO=/public/home/ac9nhstknb/q4main
PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
REPORT="$REPO/acceptance/reports"
JOB="${SLURM_JOB_ID:-manual}"

mkdir -p "$REPORT"

echo "[$(date +%H:%M:%S)] job=$JOB host=$(hostname) cpus=$SLURM_CPUS_PER_TASK"
echo "[$(date +%H:%M:%S)] tasks=$SLURM_NTASKS cpus_on_node=$SLURM_CPUS_ON_NODE"

"$PY" "$REPO/acceptance/slurm/p2_cpu_scale.py" \
    > "$REPORT/p2-$JOB.json" 2> "$REPORT/p2-$JOB.summary.txt"

rc=$?
echo "[$(date +%H:%M:%S)] rc=$rc"
cat "$REPORT/p2-$JOB.summary.txt"
exit $rc
