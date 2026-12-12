#!/bin/bash
#SBATCH -J q4-startchk
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=none
#SBATCH -t 00:20:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/startchk-%j.out
#
# 生产启动脚本 self-check：ABI 预检 + 严格导入（不启动服务，不需要 GPU/DCU）。
set -u
REPO=/public/home/ac9nhstknb/q4main
EV=$REPO/acceptance/reports/evidence/startchk-${SLURM_JOB_ID}; mkdir -p "$EV"
exec > >(tee "$EV/check.out") 2>&1
echo "job=$SLURM_JOB_ID host=$(hostname) $(date -u +%FT%TZ)"
module load apps/apptainer/1.3.4 || { echo FAILED; exit 1; }

apptainer exec --cleanenv \
  --bind /public/home/ac9nhstknb:/public/home/ac9nhstknb \
  --bind /public/software/compiler:/public/software/compiler:ro \
  /public/home/ac9nhstknb/q4sandbox bash -lc '
    export Q4_PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
    export Q4_PY_SP=/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
    export Q4_DTK=/public/software/compiler/dtk-26.04
    export LD_LIBRARY_PATH=/public/software/compiler/dtk-26.04/.hyhal/rocm_smi/lib:/public/software/compiler/dtk-26.04/lib:/public/software/compiler/dtk-26.04/lib64:/public/software/compiler/dtk-26.04/hip/lib
    export PYTHONPATH=$Q4_PY_SP
    bash /public/home/ac9nhstknb/q4main/ops/launch/start_hygon.sh --check 2>&1 | tail -12
  '
echo "=== done $(date -u +%FT%TZ) ==="
