#!/bin/bash
#SBATCH -J a12b-dtk26bind
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1 --gres=none
#SBATCH -c 8 --mem=16G
#SBATCH -t 00:50:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/%x-%j.log
set -uo pipefail
module load apps/apptainer/1.3.4 2>/dev/null || source /etc/profile.d/modules.sh 2>/dev/null && module load apps/apptainer/1.3.4 2>/dev/null
command -v apptainer || echo "APPT_MISSING"
cd /public/home/ac9nhstknb/q4main
echo "git_sha=$(git rev-parse --short HEAD)"
SB=/public/home/ac9nhstknb/q4sandbox
DTK26=/public/software/compiler/dtk-26.04
Q4PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
echo "===== 1. host DTK 26.04 参照 ====="
ls -l $DTK26/hip/lib/libgalaxyhip.so* 2>/dev/null | head -3
sha256sum $(readlink -f $DTK26/hip/lib/libgalaxyhip.so*) 2>/dev/null | head -2
echo "===== 2. 容器默认（未绑定）解析 ====="
apptainer exec --cleanenv --bind /public/home/ac9nhstknb "$SB" bash -c \
  'readlink -f /opt/dtk/hip/lib/libgalaxyhip.so; sha256sum $(readlink -f /opt/dtk/hip/lib/libgalaxyhip.so)' 2>&1 | tail -2
echo "===== 3. 绑定 26.04 覆盖 /opt/dtk ====="
apptainer exec --cleanenv --bind /public/home/ac9nhstknb --bind "$DTK26:/opt/dtk" "$SB" bash -c \
  'echo "maps:"; grep -c . /proc/self/maps; readlink -f /opt/dtk/hip/lib/libgalaxyhip.so; sha256sum $(readlink -f /opt/dtk/hip/lib/libgalaxyhip.so); \
   echo "ldd-python:"; ldd $Q4PY 2>/dev/null | grep -E "galaxyhip|libstdc|rccl|libc.so" ' \
  2>&1 | tail -8
echo "===== 4. 运行时实际加载（maps + 导入 vllm） ====="
apptainer exec --cleanenv --bind /public/home/ac9nhstknb --bind "$DTK26:/opt/dtk" "$SB" bash -c \
  "$Q4PY -c \"import torch,os;print('torch',torch.__version__);\
   m=open('/proc/self/maps').read();\
   [print('LOADED',l.split()[-1]) for l in m.splitlines() if 'galaxyhip' in l or 'libstdc++.so' in l][:4]\" " \
  2>&1 | grep -E "torch|LOADED|Error|error" | head -6
echo "===== 5. 27 kernel 离线编译 + 接线 ====="
bash tools/build_ops.sh > /tmp/a12_build.log 2>&1; BR=$?
echo "build_ops rc=$BR"; tail -5 /tmp/a12_build.log
if [ -f acceptance/checks_hsaco/run_hsaco.sbatch ]; then
  grep -c "hsaco" /tmp/a12_build.log || true
fi
echo "===== VERDICT ====="
echo "VERDICT: A12_BIND_DONE build_rc=$BR"
