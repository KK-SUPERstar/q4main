#!/bin/bash
#SBATCH -J q4-abiload
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=none
#SBATCH -t 00:40:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/abiload-%j.out
#
# ABI_FREEZE 恢复验证：在冻结容器 + 固定 libstdc++ + 真 libglog.so.1 下，
# 逐模块验证 DT_NEEDED 解析（LD_DEBUG=libs 取证），不申请 GPU/DCU。
set -u
REPO=/public/home/ac9nhstknb/q4main
EV=$REPO/acceptance/reports/evidence/abi-load-${SLURM_JOB_ID}
mkdir -p "$EV"
exec > >(tee "$EV/probe.out") 2>&1

echo "=== ABI load probe ==="
echo "job=$SLURM_JOB_ID host=$(hostname) $(date -u +%FT%TZ)"
module load apps/apptainer/1.3.4 || { echo "apptainer module FAILED"; exit 1; }

SB=/public/home/ac9nhstknb/q4sandbox
GLOG=$REPO/libs/glog1/lib64
GXX13=$REPO/libs/gcc13
SP=/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
Q4PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
DTK=/public/software/compiler/dtk-26.04

echo "--- artifacts ---"
ls -l "$GLOG/libglog.so.1" "$GXX13/libstdc++.so.6.0.32" 2>&1
readelf -d "$GLOG/libglog.so.0.6.0" | grep SONAME

echo
echo "--- ld.so resolution of vllm_fl._C NEEDED (inside frozen rootfs) ---"
apptainer exec --cleanenv \
  --bind /public/home/ac9nhstknb:/public/home/ac9nhstknb \
  --bind /public/software/compiler:/public/software/compiler:ro \
  "$SB" bash -lc "
    export LD_LIBRARY_PATH=$GLOG:$GXX13:$SP/torch/lib:$SP/torch.libs:$DTK/lib:$DTK/hip/lib:$DTK/hsa/lib
    echo '[ldd]'
    ldd $SP/vllm_fl/_C.cpython-310-x86_64-linux-gnu.so 2>&1 | sed 's/^/  /'
    echo '[LD_DEBUG glog resolve]'
    LD_DEBUG=libs $SP/../../../bin/python3 -c 'pass' 2>/dev/null || true
  " 2>&1 | tee "$EV/ldd.out"

echo
echo "--- import chain (6 modules) ---"
apptainer exec --cleanenv \
  --bind /public/home/ac9nhstknb:/public/home/ac9nhstknb \
  --bind /public/software/compiler:/public/software/compiler:ro \
  "$SB" bash -lc "
    export LD_LIBRARY_PATH=$GLOG:$GXX13:$SP/torch/lib:$SP/torch.libs:$DTK/lib:$DTK/hip/lib:$DTK/hsa/lib
    export PYTHONPATH=$SP
    $Q4PY - <<'PY'
import json, os, importlib
res = {}
for mod in ['triton', 'xgrammar', 'llguidance', 'torch', 'vllm', 'vllm_fl', 'vllm_fl._C']:
    try:
        m = importlib.import_module(mod)
        res[mod] = 'OK ' + str(getattr(m, '__version__', ''))[:24]
    except Exception as e:
        res[mod] = 'FAIL %s: %s' % (type(e).__name__, str(e)[:200])
print(json.dumps(res, indent=1, ensure_ascii=False))
PY
  " 2>&1 | tee "$EV/imports.out"

echo
echo "--- control: same probe WITHOUT glog1 on LD_LIBRARY_PATH ---"
apptainer exec --cleanenv \
  --bind /public/home/ac9nhstknb:/public/home/ac9nhstknb \
  --bind /public/software/compiler:/public/software/compiler:ro \
  "$SB" bash -lc "
    export LD_LIBRARY_PATH=$GXX13:$SP/torch/lib:$SP/torch.libs:$DTK/lib:$DTK/hip/lib:$DTK/hsa/lib
    export PYTHONPATH=$SP
    $Q4PY -c 'import vllm_fl._C' 2>&1 | tail -3
  " 2>&1 | tee "$EV/control_no_glog.out"

echo "=== done $(date -u +%FT%TZ) ==="
