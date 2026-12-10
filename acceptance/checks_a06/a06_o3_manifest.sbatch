#!/bin/bash
#SBATCH -J q4-a06-manifest
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH -t 00:25:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/a06-manifest-%j.out
# Full-suite offline audit at -O3; emits acceptance/reports/hsaco_manifest.json.
# CPU-only: no GPU/DCU requested, no model weight loaded.
set -e
source tools/activate_q4env.sh
cd /public/home/ac9nhstknb/q4main
SHA=$(git rev-parse --short HEAD)
echo "git_sha=$SHA"
export Q4_GIT_SHA=$SHA
WORK="$HOME/q4work/a06-manifest-$SLURM_JOB_ID"
mkdir -p "$WORK"
PYTHONPATH=$PWD:$Q4SP:$PWD/acceptance $Q4PY acceptance/gpu_offline/offline_audit.py \
  "$WORK" acceptance/reports/hsaco_manifest.json
echo "== manifest audit exit=$? =="
sacct -j $SLURM_JOB_ID --format=JobID,Partition,AllocCPUS,Elapsed,State,ExitCode,MaxRSS -n
