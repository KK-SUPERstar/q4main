#!/bin/bash
#SBATCH -J q4-a11-glibc
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=none
#SBATCH -t 01:30:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/a11-%j.out
#
# A11: GLIBC/ABI audit + Apptainer sandbox feasibility probe.
# No GPU/DCU requested. Sandbox unpacked once to node-local /tmp; all probes
# run against the sandbox directory (no repeated SIF conversion, no squashfuse).

set -u

EV=/public/home/ac9nhstknb/q4main/acceptance/reports/evidence/a11-${SLURM_JOB_ID}
mkdir -p "$EV"
exec > >(tee "$EV/host_probe.out") 2>&1

echo "===== A11 host compute node probe ====="
echo "job_id=$SLURM_JOB_ID"
date -u +"probe_time=%Y-%m-%dT%H:%M:%SZ"
echo "host=$(hostname)"
echo "kernel=$(uname -r)"
[ -r /etc/os-release ] && cat /etc/os-release | head -3
echo "libc_loader_version=$(ldd --version 2>/dev/null | head -1)"
echo "gnu_libc_version=$(getconf GNU_LIBC_VERSION 2>/dev/null)"
echo "--- tmp space ---"
df -h /tmp
free -g

module load apps/apptainer/1.3.4 || { echo "apptainer module load FAILED"; exit 1; }
which apptainer
apptainer version 2>&1 | head -2

IMG=/public/software/VersionHub/af3/ai4s-af3_dtk25042.sif
export APPTAINER_TMPDIR=/tmp/a11tmp APPTAINER_CACHEDIR=/tmp/a11cache
rm -rf /tmp/a11tmp /tmp/a11cache /tmp/q4img
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

echo
echo "===== sandbox build (one-time unpack; recorded elapsed) ====="
SECONDS=0
if ! apptainer build --force --sandbox /tmp/q4img "$IMG" ; then
  echo "plain sandbox build failed; retry with --fakeroot"
  apptainer build --fakeroot --force --sandbox /tmp/q4img "$IMG"
fi
echo "sandbox_build_elapsed_s=$SECONDS"
du -sh /tmp/q4img | tee "$EV/sandbox_size.txt"

SB=/tmp/q4img
echo
echo "===== sandbox rootfs static inspection (no apptainer exec) ====="
echo "--- /etc/os-release ---"
cat "$SB/etc/os-release" 2>/dev/null || echo MISSING

echo "--- container libc / loader ---"
ls -l "$SB/lib/x86_64-linux-gnu/libc.so.6" "$SB/lib64/ld-linux-x86-64.so.2" 2>/dev/null || true
for lc in "$SB/lib/x86_64-linux-gnu/libc.so.6" "$SB/lib64/libc.so.6"; do
  if [ -f "$lc" ]; then
    echo "container_libc=$lc"
    strings "$lc" 2>/dev/null | grep -oE 'GLIBC_[0-9.]+' | sort -V | uniq | tail -3
    readelf -V "$lc" 2>/dev/null | grep -oE 'GLIBC_[0-9.]+' | sort -V | uniq | tail -3
  fi
done
ldl="$SB/lib64/ld-linux-x86-64.so.2"
[ -f "$ldl" ] && { echo "container_loader=$ldl"; strings "$ldl" | grep -oE 'GLIBC_[0-9.]+' | sort -V | uniq | tail -2; }

echo "--- container libstdc++ provided max versions ---"
for l in "$SB"/usr/lib/x86_64-linux-gnu/libstdc++.so.6* "$SB"/lib/x86_64-linux-gnu/libstdc++.so.6*; do
  [ -f "$l" ] || continue
  echo "container_libstdcxx=$l"
  strings "$l" 2>/dev/null | grep -oE 'GLIBCXX_[0-9.]+' | sort -V | uniq | tail -2
  strings "$l" 2>/dev/null | grep -oE 'CXXABI_[0-9.]+' | sort -V | uniq | tail -2
done

echo "--- container DTK layout ---"
ls "$SB/opt" 2>/dev/null || echo "no /opt in sandbox"
find "$SB/opt" -maxdepth 4 \( -name '.dtk_version' -o -name 'rocm_version' -o -name 'version-libs' \) 2>/dev/null | while read -r f; do echo "## $f"; cat "$f"; echo; done
find "$SB/opt" -maxdepth 4 \( -name 'libgalaxyhip*' -o -name 'libamdhip64*' -o -name 'libhsa-runtime64*' -o -name 'librccl*' \) 2>/dev/null | head -20

echo "--- container python / preinstalled packages ---"
for py in "$SB/usr/bin/python3" "$SB/usr/local/bin/python3"; do
  [ -x "$py" ] && { echo "container_python=$py"; "$py" -V 2>&1; }
done
ls "$SB"/usr/lib/python3*/dist-packages 2>/dev/null | head -20
ls "$SB"/usr/local/lib/python3*/dist-packages 2>/dev/null | head -20

echo
echo "===== apptainer exec batch (binds, single invocation) ====="
apptainer exec --cleanenv \
  --bind /public/home/ac9nhstknb:/public/home/ac9nhstknb \
  --bind /public/software/compiler:/public/software/compiler:ro \
  /tmp/q4img bash -lc '
set -u
export Q4HOME=/public/home/ac9nhstknb
export Q4DTK=/public/software/compiler/dtk-26.04
export Q4PY=$Q4HOME/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
export Q4SP=$Q4HOME/qwen4_vllm/venv310/lib/python3.10/site-packages
export LD_LIBRARY_PATH=$Q4SP/torch/lib:$Q4SP/torch.libs:$Q4DTK/lib:$Q4DTK/hip/lib:$Q4DTK/hsa/lib
echo "container_inside: $(cat /etc/os-release 2>/dev/null | grep PRETTY_NAME)"
echo "container_loader_check=$(/lib64/ld-linux-x86-64.so.2 --version 2>/dev/null | head -1)"
echo "q4py_path=$Q4PY"
$Q4PY -V 2>&1
PYTHONPATH=$Q4SP "$Q4PY" - <<PY
import sys, json, platform
out = {"python": sys.version.split()[0], "platform": platform.platform()}
def probe(name, mod):
    try:
        m = __import__(mod)
        out[name] = getattr(m, "__version__", "present(no __version__)")
        if name == "torch":
            out["torch_hip"] = getattr(m.version, "hip", "MISSING")
            out["torch_cuda"] = getattr(m.version, "cuda", "MISSING")
    except Exception as e:
        out[name] = "MISSING: %s: %s" % (type(e).__name__, str(e)[:160])
probe("torch", "torch")
probe("vllm", "vllm")
probe("triton", "triton")
probe("xgrammar", "xgrammar")
print("packages=" + json.dumps(out, sort_keys=True))
PY
echo "--- image DTK libs visible inside container ---"
ls /opt 2>/dev/null
ldconfig -p 2>/dev/null | grep -iE "galaxyhip|amdhip64|hsa-runtime|rccl" | head
' 2>&1 | tee "$EV/exec_probe.out"

echo
echo "===== A11 done ====="
date -u +"finish_time=%Y-%m-%dT%H:%M:%SZ"
