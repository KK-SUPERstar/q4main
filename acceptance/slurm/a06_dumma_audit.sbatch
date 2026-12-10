#!/bin/bash
#SBATCH -J q4-a06-dumma
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH -t 00:15:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/dumma-%j.out
set -e
source tools/activate_q4env.sh
SHA=$(git -C /public/home/ac9nhstknb/q4main rev-parse --short HEAD)
echo "git_sha=$SHA"
cd /public/home/ac9nhstknb/q4main
Q4_AUDIT_ONLY=gemm_dumma PYTHONPATH=$PWD:$Q4SP:$PWD/acceptance $Q4PY acceptance/gpu_offline/offline_audit.py $HOME/q4work/dumma-$SLURM_JOB_ID > acceptance/reports/dumma-$SLURM_JOB_ID.json
echo "== mfma lines =="
grep -c "v_mfma" acceptance/reports/dumma-$SLURM_JOB_ID.json || true
