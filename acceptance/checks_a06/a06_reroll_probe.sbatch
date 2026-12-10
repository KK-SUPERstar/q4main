#!/bin/bash
#SBATCH -J q4-a06-reroll
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH -t 00:15:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/a06-reroll-%j.out
# Static v_mmac count vs llc opt level (re-roll evidence). CPU-only, no DCU, no weights.
set -e
source tools/activate_q4env.sh
cd /public/home/ac9nhstknb/q4main
SHA=$(git rev-parse --short HEAD)
echo "git_sha=$SHA"
export Q4_GIT_SHA=$SHA
WORK="$HOME/q4work/a06-reroll-$SLURM_JOB_ID"
mkdir -p "$WORK"
PYTHONPATH=$PWD:$Q4SP:$PWD/acceptance $Q4PY acceptance/checks_a06/reroll_probe.py "$WORK" | tee "$WORK/reroll.json"
echo "== reroll probe exit=${PIPESTATUS[0]} =="
sacct -j $SLURM_JOB_ID --format=JobID,Partition,AllocCPUS,Elapsed,State,ExitCode,MaxRSS -n
