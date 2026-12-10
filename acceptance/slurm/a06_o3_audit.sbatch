#!/bin/bash
#SBATCH -J q4-a06-o3
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH -t 00:25:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/o3-%j.out
set -e
source tools/activate_q4env.sh
cd /public/home/ac9nhstknb/q4main
echo "git_sha=$(git rev-parse --short HEAD)"
PYTHONPATH=$PWD:$Q4SP:$PWD/acceptance $Q4PY acceptance/gpu_offline/offline_audit.py $HOME/q4work/o3-$SLURM_JOB_ID > acceptance/reports/o3-$SLURM_JOB_ID.json
