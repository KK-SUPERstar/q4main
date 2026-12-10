#!/bin/bash
#SBATCH --job-name=q4-p0-abi-ctr
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/p0-abi-ctr-%j.out

# P0.1 follow-up. The bare-node run settled one question and raised a bigger one:
#
#   * the pinned libstdc++ *is* the one mapped (/proc/self/maps proves it), and
#   * the chain still fails, and not one remaining failure is GLIBCXX.
#
# The bare-node blockers are glibc versions, not libstdc++:
#   triton      needs libm.so.6 GLIBC_2.29   (node has glibc 2.28)
#   enginecore  needs libc.so.6 GLIBC_2.30   (llguidance native extension)
# plus a packaging miss: libglog.so.1 is not on the search path at all.
#
# Conclusion being tested here: the container is mandatory AND the pinned
# libstdc++ is still required inside it, because the image's libstdc++ tops out
# at GLIBCXX_3.4.30 while vllm_fl/_C was built against 3.4.32.
#
# A module that fails only because no GPU is present is SKIP, never FAIL: on a
# CPU-only node it says nothing about the ABI.

set -uo pipefail
cd /public/home/ac9nhstknb/q4main
echo "job=$SLURM_JOB_ID node=$(hostname) git_sha=$(git rev-parse --short HEAD) at=$(date -Iseconds)"

SIF=/public/software/VersionHub/af3/ai4s-af3_dtk25042.sif
SBX=/public/home/ac9nhstknb/q4sandbox
ISO=/public/home/ac9nhstknb/q4main/libs/gcc13
VENVSP=/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
Q4DTK=/public/software/compiler/dtk-26.04
Q4PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10

# torch ships glog under a hashed soname while the extension asks for the plain
# one. Keep that alias in its own directory so it never doubles as evidence for
# the libstdc++ question: mixing the two made an earlier round look as if the
# container's GLIBCXX 3.4.30 were sufficient when the real miss was the alias.
ALIAS=$HOME/q4main/libs/alias
mkdir -p "$ALIAS"
ln -sfn "$VENVSP/torch.libs/libglog-6ed04f2c.so.0.0.0" "$ALIAS/libglog.so.1"
ls -la "$ALIAS" "$ISO"

module load apps/apptainer/1.3.4 2>/dev/null || true
command -v apptainer >/dev/null || { echo "VERDICT: APPTAINER_UNAVAILABLE"; exit 9; }

if [ ! -x "$SBX/bin/bash" ]; then
  echo "== building sandbox (once) =="
  t0=$(date +%s)
  apptainer build --sandbox "$SBX" "$SIF" >/dev/null 2>&1 || {
    echo "VERDICT: SANDBOX_BUILD_FAILED"; exit 9; }
  echo "sandbox_build_seconds=$(( $(date +%s) - t0 ))"
fi
echo "== container glibc / libstdc++ =="
apptainer exec --cleanenv "$SBX" ldd --version 2>&1 | head -1
strings "$SBX/usr/lib/x86_64-linux-gnu/libstdc++.so.6" 2>/dev/null \
  | grep -oE "GLIBCXX_3\.4\.[0-9]+" | sort -uV | tail -1

DTKLIBS=$(find "$Q4DTK" -maxdepth 3 -type d \( -name lib -o -name lib64 -o -name rocm_smi \) 2>/dev/null \
  | sort | tr '\n' ':')
echo "== DTK lib dirs on the search path =="
echo "$DTKLIBS" | tr ':' '\n' | sed '/^$/d'
BASE_LDPATH="$VENVSP/torch/lib:$VENVSP/torch.libs:$DTKLIBS:$HOME/.q4lib/lib:$HOME/q4main/libs/alias"

run_in_container() {
  local tag="$1" extra="$2"
  apptainer exec --cleanenv --bind "$HOME:$HOME" --bind "$ISO:$ISO" \
    --bind "$Q4DTK:$Q4DTK" "$SBX" \
    env "LD_LIBRARY_PATH=$extra$BASE_LDPATH" \
        PYTHONPATH="$VENVSP" \
    "$Q4PY" - "$tag" <<'PY'
import importlib, sys
tag = sys.argv[1]
mods = [("torch", "torch"), ("triton", "triton"), ("vllm", "vllm"),
        ("vllm_fl._C", "vllm_fl._C"), ("enginecore", "vllm.v1.engine.core"),
        ("worker", "vllm.v1.worker.gpu_worker"), ("platform", "vllm.platforms")]
DEVICE = ("No HIP GPUs", "No CUDA", "no HIP", "CUDA driver", "no ROCm",
          "HIP runtime", "no GPU")
abi_fail = skip = 0
for label, m in mods:
    try:
        importlib.import_module(m)
        print(f"  [{tag}] {label:12s} OK")
    except BaseException as e:
        msg = (str(e).splitlines()[0] if str(e) else "")[:190]
        if any(h in msg for h in DEVICE):
            skip += 1
            print(f"  [{tag}] {label:12s} SKIP device-unavailable: {msg}")
        else:
            abi_fail += 1
            print(f"  [{tag}] {label:12s} FAIL {type(e).__name__}: {msg}")
mapped = set()
try:
    for line in open("/proc/self/maps"):
        p = line.split()[-1] if line.split() else ""
        if "libstdc++" in p or "libglog" in p:
            mapped.add(p)
except Exception:
    pass
print(f"  [{tag}] runtime mapped: {sorted(mapped) or 'none'}")
print(f"  [{tag}] summary abi_fail={abi_fail} device_skip={skip}/{len(mods)}")
sys.exit(1 if abi_fail else 0)
PY
  return $?
}

echo "== A) container as delivered (image libstdc++ only) =="
A_EXTRA=""
run_in_container "ctr" "$A_EXTRA"; A_RC=$?

echo "== B) container + pinned libstdc++ first on the path =="
run_in_container "ctr+pin" "$ISO:"; B_RC=$?

echo "@@RESULT A_fail=$A_RC B_fail=$B_RC"
if [ "$B_RC" -eq 0 ] && [ "$A_RC" -ne 0 ]; then
  echo "VERDICT: CONTAINER_PLUS_PINNED_LIB_LOADS_PRODUCTION_CHAIN"
elif [ "$A_RC" -eq 0 ] && [ "$B_RC" -eq 0 ]; then
  echo "VERDICT: CONTAINER_ALONE_SUFFICES"
else
  echo "VERDICT: ABI_STILL_BROKEN_IN_CONTAINER"
fi
echo "== done =="
