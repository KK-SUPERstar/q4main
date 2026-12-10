#!/bin/bash
#SBATCH --job-name=q4-p0-abi
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/p0-abi-%j.out

# P0.1: prove the pinned GCC-13 libstdc++ actually lets the production entry
# chain load on a BARE compute node (glibc 2.28 / GLIBCXX 3.4.25).
#
# Nothing here touches a GPU: every step is an import, not a device init.
# The verdict needs two independent pieces of evidence:
#   1. all 7 modules import with the isolation library on LD_LIBRARY_PATH, and
#   2. /proc/self/maps shows libstdc++ was really resolved to the pinned file
#      (a passing import through the wrong library would be a false positive).

set -uo pipefail
cd /public/home/ac9nhstknb/q4main
echo "job=$SLURM_JOB_ID node=$(hostname) git_sha=$(git rev-parse --short HEAD) at=$(date -Iseconds)"

source tools/activate_q4env.sh
VENVSP=/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
ISO=/public/home/ac9nhstknb/q4main/libs/gcc13

echo "== host ABI baseline (bare node) =="
ldd --version 2>&1 | head -1
strings /usr/lib64/libstdc++.so.6 2>/dev/null | grep -oE "GLIBCXX_3\.4\.[0-9]+" | sort -uV | tail -1
strings /usr/lib64/libstdc++.so.6 2>/dev/null | grep -oE "CXXABI_1\.3\.[0-9]+" | sort -uV | tail -1

echo "== pinned isolation lib identity =="
ls -la "$ISO/libstdc++.so.6" || { echo "VERDICT: PINNED_LIB_MISSING"; exit 9; }
readlink -f "$ISO/libstdc++.so.6"
strings "$ISO/libstdc++.so.6" | grep -oE "GLIBCXX_3\.4\.[0-9]+" | sort -uV | tail -1
objdump -T "$ISO/libstdc++.so.6" | grep -oE "GLIBC_[0-9.]+" | sort -uV | tail -1
sha256sum -c "$ISO/SHA256SUMS" || { echo "VERDICT: PINNED_LIB_HASH_MISMATCH"; exit 9; }

probe() {
  local tag="$1"
  "$Q4PY" - "$tag" <<'PY'
import importlib, sys
tag = sys.argv[1]
mods = [
    ("torch", "torch"),
    ("triton", "triton"),
    ("vllm", "vllm"),
    ("vllm_fl._C", "vllm_fl._C"),
    ("enginecore", "vllm.v1.engine.core"),
    ("worker", "vllm.v1.worker.gpu_worker"),
    ("platform", "vllm.platforms"),
]
fail = 0
for label, m in mods:
    try:
        importlib.import_module(m)
        print(f"  [{tag}] {label:12s} OK")
    except BaseException as e:
        fail += 1
        msg = str(e).splitlines()[0][:160] if str(e) else type(e).__name__
        print(f"  [{tag}] {label:12s} FAIL {type(e).__name__}: {msg}")
# hard evidence: which libstdc++ the loader actually mapped
mapped = set()
try:
    with open("/proc/self/maps") as fh:
        for line in fh:
            p = line.split()[-1] if line.split() else ""
            if "libstdc++" in p:
                mapped.add(p)
except Exception:
    pass
print(f"  [{tag}] libstdc++ mapped: {sorted(mapped) or 'none'}")
print(f"  [{tag}] summary fail={fail}/{len(mods)}")
sys.exit(1 if fail else 0)
PY
  return $?
}

echo "== A) bare node, no isolation (expected to fail on triton/vllm_fl) =="
LD_LIBRARY_PATH="$VENVSP/torch/lib:$VENVSP/torch.libs:$Q4LIBS:${LD_LIBRARY_PATH:-}" probe "bare"; A_RC=$?

echo "== B) bare node + pinned GCC13 libstdc++ =="
LD_LIBRARY_PATH="$ISO:$VENVSP/torch/lib:$VENVSP/torch.libs:$Q4LIBS:${LD_LIBRARY_PATH:-}" probe "iso"; B_RC=$?
ISO_MAPPED=$(LD_LIBRARY_PATH="$ISO:$VENVSP/torch/lib:$VENVSP/torch.libs:$Q4LIBS:${LD_LIBRARY_PATH:-}" \
  "$Q4PY" -c 'import sys
try: import torch, triton, vllm_fl._C
except BaseException: pass
seen=set()
for l in open("/proc/self/maps"):
    p=l.split()[-1] if l.split() else ""
    if "libstdc++" in p: seen.add(p)
print(" ".join(sorted(seen)))')

echo "== C) resolved libstdc++ for the vllm_fl extension =="
LD_LIBRARY_PATH="$ISO:$VENVSP/torch/lib:$VENVSP/torch.libs:$Q4LIBS:${LD_LIBRARY_PATH:-}" \
  ldd "$VENVSP/vllm_fl/_C"*.so 2>/dev/null | grep -E "libstdc\+\+|not found" | head -6

echo "== D) CXXABI/GLIBCXX symbol presence in pinned lib =="
for sym in _ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEE9_M_createERmm; do
  printf "  %s defined=%s\n" "$sym" "$(nm -D --defined-only "$ISO/libstdc++.so.6" 2>/dev/null | grep -c "$sym")"
done

echo "@@RESULT bare_fail=$A_RC iso_fail=$B_RC iso_mapped='$ISO_MAPPED'"
if [ "$B_RC" -eq 0 ] && [ "${ISO_MAPPED#*$ISO/libstdc++}" != "$ISO_MAPPED" ]; then
  echo "VERDICT: PRODUCTION_CHAIN_LOADS_ON_BARE_NODE_WITH_PINNED_LIB"
elif [ "$A_RC" -eq 0 ] && [ "$B_RC" -eq 0 ]; then
  echo "VERDICT: INCONCLUSIVE_BARE_ALREADY_PASSES"
elif [ "$B_RC" -ne 0 ]; then
  echo "VERDICT: ISOLATION_INSUFFICIENT_NEED_CONTAINER"
else
  echo "VERDICT: INCONCLUSIVE"
fi
echo "== done =="
