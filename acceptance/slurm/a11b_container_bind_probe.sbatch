#!/bin/bash
#SBATCH -J q4-a11b-cntr
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=none
#SBATCH -t 00:40:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/a11b-%j.out
#
# A11b: follow-up container probe with host driver userspace (/usr/local/hyhal)
# passed through read-only, to separate "user态 ABI blocked" from
# "driver/HSA userspace missing". No GPU/DCU requested.

set -u

EV=/public/home/ac9nhstknb/q4main/acceptance/reports/evidence/a11b-${SLURM_JOB_ID}
mkdir -p "$EV"
exec > >(tee "$EV/host_probe.out") 2>&1

echo "===== A11b host compute node probe ====="
date -u +"probe_time=%Y-%m-%dT%H:%M:%SZ"
echo "host=$(hostname) kernel=$(uname -r)"
ldd --version | head -1
getconf GNU_LIBC_VERSION
df -h /tmp | tail -1

module load apps/apptainer/1.3.4 || { echo "apptainer module load FAILED"; exit 1; }
IMG=/public/software/VersionHub/af3/ai4s-af3_dtk25042.sif
export APPTAINER_TMPDIR=/tmp/a11btmp APPTAINER_CACHEDIR=/tmp/a11bcache
rm -rf /tmp/a11btmp /tmp/a11bcache /tmp/q4img
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

echo
echo "===== sandbox build (one-time unpack) ====="
SECONDS=0
apptainer build --force --sandbox /tmp/q4img "$IMG" || apptainer build --fakeroot --force --sandbox /tmp/q4img "$IMG"
echo "sandbox_build_elapsed_s=$SECONDS"
du -sh /tmp/q4img | tee "$EV/sandbox_size.txt"

echo
echo "===== exec batch: binds + passthrough driver userspace ====="
apptainer exec --cleanenv \
  --bind /public/home/ac9nhstknb:/public/home/ac9nhstknb \
  --bind /public/software/compiler:/public/software/compiler:ro \
  --bind /usr/local/hyhal:/usr/local/hyhal:ro \
  /tmp/q4img bash -lc '
set -u
export Q4HOME=/public/home/ac9nhstknb
export Q4DTK=/public/software/compiler/dtk-26.04
export Q4PY=$Q4HOME/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
export Q4SP=$Q4HOME/qwen4_vllm/venv310/lib/python3.10/site-packages
export LD_LIBRARY_PATH=$Q4SP/torch/lib:$Q4SP/torch.libs:$Q4DTK/lib:$Q4DTK/hip/lib:$Q4DTK/hsa/lib:$Q4DTK/.hyhal/lib:$Q4DTK/.hyhal/rocm_smi/lib:/usr/local/hyhal/lib
echo "container_inside: $(grep PRETTY_NAME /etc/os-release)"
echo "loader=$(/lib64/ld-linux-x86-64.so.2 --version 2>/dev/null | head -1)"
ls -l /usr/local/hyhal/lib/librocm_smi64* /usr/local/hyhal/lib/libhsa-runtime64* 2>/dev/null
echo "--- ldd libtorch_hip (unresolved only) ---"
ldd $Q4SP/torch/lib/libtorch_hip.so 2>/dev/null | grep -iE "not found" || echo "no unresolved NEEDED"
$Q4PY -V 2>&1
PYTHONPATH=$Q4SP "$Q4PY" - <<PY
import sys, json, platform, ctypes
out = {"python": sys.version.split()[0], "platform": platform.platform()}
def probe(name, mod):
    try:
        m = __import__(mod)
        out[name] = getattr(m, "__version__", "present(no __version__)")
        if name == "torch":
            out["torch_hip"] = getattr(m.version, "hip", "MISSING")
    except Exception as e:
        out[name] = "MISSING: %s: %s" % (type(e).__name__, str(e)[:200])
probe("torch", "torch")
probe("vllm", "vllm")
probe("triton", "triton")
probe("xgrammar", "xgrammar")
print("packages=" + json.dumps(out, sort_keys=True))
PY
echo "--- image DTK 25.04.2 vs host DTK 26.04 ---"
ls /opt/dtk 2>/dev/null; ls /opt/dtk-25.04.2-beta-bugfix-0921-ubuntu20.04/hip/lib/libgalaxyhip* 2>/dev/null
cat /opt/dtk-25.04.2-beta-bugfix-0921-ubuntu20.04/.dtk_version 2>/dev/null
' 2>&1 | tee "$EV/exec_probe.out"

echo
echo "===== A11b done ====="
date -u +"finish_time=%Y-%m-%dT%H:%M:%SZ"
