#!/bin/bash
#SBATCH --job-name=q4-dumma-cands
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/dumma-cands-%j.out

set -euo pipefail
cd /public/home/ac9nhstknb/q4main
echo "job=$SLURM_JOB_ID git_sha=$(git rev-parse --short HEAD) at $(date -Iseconds)"

source tools/activate_q4env.sh
set +u; . "$Q4DTK/env.sh"; set -u

SRC=ops/gfx906/src/gemm/gemm_dumma_candidates.hip
BENCH=ops/gfx906/bench/bench_dumma_candidates.cpp
OUT=$HOME/q4work/dumma-cands-$SLURM_JOB_ID
mkdir -p "$OUT"

export LD_LIBRARY_PATH="$Q4DTK/lib:$Q4DTK/hip/lib:$LD_LIBRARY_PATH"

echo "== compile candidate .so (-O3, gfx936) =="
$Q4DTK/llvm/bin/clang++ -x hip --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared \
  -I$Q4DTK/include -I$Q4DTK/hip/include \
  "$SRC" -o "$OUT/libgemm_dumma_candidates.so"

echo "== compile bench host (g++) =="
g++ -O2 -std=c++17 "$BENCH" -L"$OUT" -L$Q4DTK/hip/lib -lgemm_dumma_candidates -lamdhip64 -o "$OUT/bench"

export LD_LIBRARY_PATH="$OUT:$LD_LIBRARY_PATH"
echo "== cpu-ref equivalence =="
"$OUT/bench" --cpu-ref | tail -60

echo "== static ISA census (candidate .so device asm) =="
$Q4DTK/llvm/bin/clang++ -x hip --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared \
  -I$Q4DTK/include -I$Q4DTK/hip/include -S -emit-llvm "$SRC" -o "$OUT/cands.ll"
# per-candidate mmac census at ISA level: compile device-only asm per kernel
$Q4DTK/llvm/bin/clang++ -x hip --offload-arch=gfx936 -O3 -std=c++17 -fPIC \
  -I$Q4DTK/include -I$Q4DTK/hip/include --cuda-device-only -S "$SRC" -o "$OUT/cands_device.s"
echo "device asm size: $(wc -l < "$OUT/cands_device.s")"
grep -c "v_mmac" "$OUT/cands_device.s" || true
grep -c "ds_read" "$OUT/cands_device.s" || true
grep -c "v_pk_fma" "$OUT/cands_device.s" || true
echo "== done =="
