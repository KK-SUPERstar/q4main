#!/bin/bash
#SBATCH -J q4-hcprobe
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=none
#SBATCH -t 00:20:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/hcprobe-%j.out
#
# 安装态 HC 融合路径可用性探针（只读，GPU/DCU=0）。
set -u
REPO=/public/home/ac9nhstknb/q4main
SP=/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
EV=$REPO/acceptance/reports/evidence/hcprobe-${SLURM_JOB_ID}
mkdir -p "$EV"; exec > >(tee "$EV/probe.out") 2>&1
echo "job=$SLURM_JOB_ID host=$(hostname) $(date -u +%FT%TZ)"
module load apps/apptainer/1.3.4 || { echo FAILED; exit 1; }
SB=/public/home/ac9nhstknb/q4sandbox
apptainer exec --cleanenv \
  --bind /public/home/ac9nhstknb:/public/home/ac9nhstknb \
  --bind /public/software/compiler:/public/software/compiler:ro \
  "$SB" bash -lc '
    export ROCM_PATH=/public/software/compiler/dtk-26.04
    export PATH=$ROCM_PATH/bin:$PATH
    export LD_LIBRARY_PATH=/public/home/ac9nhstknb/q4main/libs/glog1/lib64:/public/home/ac9nhstknb/q4main/libs/gcc13:/public/home/ac9nhstknb/q4main/vendor/src/msgpack/lib:/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/torch/lib:/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/torch.libs:$ROCM_PATH/.hyhal/rocm_smi/lib:$ROCM_PATH/lib:$ROCM_PATH/lib64:$ROCM_PATH/.hyhal/lib:$ROCM_PATH/.hyhal/lib64:$ROCM_PATH/hip/lib:$ROCM_PATH/dcc/lib:$ROCM_PATH/llvm/lib:$ROCM_PATH/opencl/lib:$ROCM_PATH/dushmem/lib:$ROCM_PATH/hsa/lib
    export PYTHONPATH=/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
    export HC_SP=$PYTHONPATH
    Q4PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
    $Q4PY /public/home/ac9nhstknb/q4main/tools/audit/hc_probe.py
  '
