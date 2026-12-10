#!/bin/bash
#SBATCH --job-name=q4-singlesrc-verify
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/singlesrc-%j.out

set -euo pipefail
cd /public/home/ac9nhstknb/q4main
echo "job=$SLURM_JOB_ID git_sha=$(git rev-parse --short HEAD) at $(date -Iseconds)"

source tools/activate_q4env.sh
set +u; . "$Q4DTK/env.sh" >/dev/null 2>&1; set -u

OLD=/public/home/ac9nhstknb/q4main/release/lib_gfx936
NEW=$HOME/q4work/singlesrc-$SLURM_JOB_ID
mkdir -p "$NEW"

echo "== rebuild from q4main source (single-source path) =="
tools/build_ops.sh gfx936 "$NEW"

echo "== compare against old release artifacts =="
for so in libq4gemv.so libq4moe.so libq4gdn.so; do
  if [ -f "$OLD/$so" ]; then
    o=$(sha256sum "$OLD/$so" | cut -d" " -f1)
    n=$(sha256sum "$NEW/$so" | cut -d" " -f1)
    if [ "$o" = "$n" ]; then st="IDENTICAL"; else st="DIFFER"; fi
    echo "$so old=$o new=$n $st"
    # deep check: embedded device code instruction census (old vs new)
    $Q4DTK/aillvm/bin/llvm-objcopy --dump-section .hip_fatbin="$NEW/$so.fat" "$NEW/$so" 2>/dev/null || true
    $Q4DTK/aillvm/bin/clang-offload-bundler --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx936 --type=o --inputs="$NEW/$so.fat" --outputs="$NEW/$so.dev.o" 2>/dev/null || true
    if [ -f "$NEW/$so.dev.o" ]; then
      $Q4DTK/aillvm/bin/llvm-objdump -d "$NEW/$so.dev.o" > "$NEW/$so.s" 2>/dev/null || true
      echo "  new $so: ins=$(grep -cE '^[0-9a-f]+:' "$NEW/$so.s") mmac=$(grep -c v_mmac "$NEW/$so.s") fmac=$(grep -c v_fmac "$NEW/$so.s") half=$(grep -cE 'v_cvt_f16|v_pk_fma_f16' "$NEW/$so.s")"
    fi
  else
    echo "$so MISSING in old release"
  fi
done

echo "== registry smoke (python import of migrated ops/common) =="
"$Q4PY" -c "import sys; sys.path.insert(0, \"/public/home/ac9nhstknb/q4main/ops/common\"); import opt_registry; print(\"opt_registry import ok\")" || echo "opt_registry import FAIL"

echo "== done =="
