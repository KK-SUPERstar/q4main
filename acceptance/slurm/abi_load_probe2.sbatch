#!/bin/bash
#SBATCH -J q4-abiload2
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=none
#SBATCH -t 00:30:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/abiload2-%j.out
#
# ABI_FREEZE 恢复验证（完整冻结环境）：容器 + 固定 libstdc++ + 真 libglog.so.1 + DTK env.sh。
# 含对照实验：抽掉 libglog.so.1 后必须精确复现 "libglog.so.1 not found"。GPU/DCU=0。
set -u
REPO=/public/home/ac9nhstknb/q4main
EV=$REPO/acceptance/reports/evidence/abi-load2-${SLURM_JOB_ID}
mkdir -p "$EV"; exec > >(tee "$EV/probe.out") 2>&1
echo "job=$SLURM_JOB_ID host=$(hostname) $(date -u +%FT%TZ)"
module load apps/apptainer/1.3.4 || { echo FAILED; exit 1; }
SB=/public/home/ac9nhstknb/q4sandbox
OUT=envexport.sh
apptainer exec --cleanenv \
  --bind /public/home/ac9nhstknb:/public/home/ac9nhstknb \
  --bind /public/software/compiler:/public/software/compiler:ro \
  "$SB" bash -lc '
    grep -vE "^\s*#|module |^$" /public/software/compiler/dtk-26.04/env.sh > /dev/null 2>&1 || true
    export ROCM_PATH=/public/software/compiler/dtk-26.04
    export PATH=$ROCM_PATH/bin:$PATH
    export LD_LIBRARY_PATH=/public/home/ac9nhstknb/q4main/libs/glog1/lib64:/public/home/ac9nhstknb/q4main/libs/gcc13:/public/home/ac9nhstknb/q4main/vendor/src/msgpack/lib:/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/torch/lib:/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/torch.libs:$ROCM_PATH/.hyhal/rocm_smi/lib:$ROCM_PATH/lib:$ROCM_PATH/lib64:$ROCM_PATH/.hyhal/lib:$ROCM_PATH/.hyhal/lib64:$ROCM_PATH/hip/lib:$ROCM_PATH/dcc/lib:$ROCM_PATH/llvm/lib:$ROCM_PATH/opencl/lib:$ROCM_PATH/dushmem/lib:$ROCM_PATH/hsa/lib
    export PYTHONPATH=/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
    Q4PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
    echo "[env] LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
    echo "[ldd grep]"
    ldd $PYTHONPATH/vllm_fl/_C.cpython-310-x86_64-linux-gnu.so 2>&1 | grep -E "glog|stdc|not found|libtorch.so|c10.so" | sed "s/^/  /"
    echo "[import]"
    $Q4PY - <<PY
import json, importlib
res={}
for m in ["triton","xgrammar","llguidance","torch","vllm","vllm_fl","vllm_fl._C"]:
    try:
        mod=importlib.import_module(m)
        res[m]="OK "+str(getattr(mod,"__version__",""))[:20]
    except Exception as e:
        res[m]="FAIL %s: %s"%(type(e).__name__,str(e)[:160])
print(json.dumps(res,indent=1,ensure_ascii=False))
PY
    echo "[control: drop glog1 from LD_LIBRARY_PATH]"
    export LD_LIBRARY_PATH=$(echo $LD_LIBRARY_PATH | sed "s#/public/home/ac9nhstknb/q4main/libs/glog1/lib64:##")
    $Q4PY -c "import vllm_fl._C" 2>&1 | tail -2
  ' 2>&1 | tee "$EV/result.out"
echo "=== done $(date -u +%FT%TZ) ==="
