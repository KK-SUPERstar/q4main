#!/bin/bash
#SBATCH --job-name=q4-a08-cntr
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --gres=none
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/a08-cntr-%j.log

# A08 round 2: run the Triton interpreter inside the DTK 25.04.2 sandbox once,
# to split "environment blocker" from "genuinely not interpreter-executable".
#
# CPU-only: no --nv, no GPU/DCU, no weight load. The sandbox is built to the
# node-local /tmp (not shared across nodes), so unpack + every check happen in
# this single job. The SIF is unpacked exactly once; afterwards we exec the
# sandbox directory only, we never re-open the .sif in a loop.

set -o pipefail

REPO=/public/home/ac9nhstknb/q4main
Q4SP=/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
Q4PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
REPORT="$REPO/acceptance/reports"
JOB="${SLURM_JOB_ID:-manual}"
IMG=/public/software/VersionHub/af3/ai4s-af3_dtk25042.sif
SANDBOX=/tmp/q4img-a08

mkdir -p "$REPORT"
cd "$REPO"

echo "[$(date +%H:%M:%S)] job=$JOB host=$(hostname) cpus=$SLURM_CPUS_PER_TASK mem=$SLURM_MEM_PER_NODE"

# --- 1. Bare-node evidence: reproduce the glibc 2.28 blocker -----------------
echo "[$(date +%H:%M:%S)] bare-node audit"
source "$REPO/tools/activate_q4env.sh" >/dev/null 2>&1
export PYTHONPATH="$REPO:$Q4SP:$REPO/acceptance"
export PYTHONDONTWRITEBYTECODE=1
AUDIT_LABEL=bare AUDIT_JSON="$REPORT/triton_coverage_bare.json" AUDIT_MD= \
    "$Q4PY" "$REPO/acceptance/ops_cpu/triton_interpret_audit.py" \
    > "$REPORT/a08-$JOB-bare.log" 2>&1
echo "[$(date +%H:%M:%S)] bare rc=$?"

# --- 2. Unpack the SIF into a node-local sandbox, exactly once ---------------
module load apps/apptainer/1.3.4
rm -rf "$SANDBOX"
echo "[$(date +%H:%M:%S)] apptainer build sandbox (once): $SANDBOX"
BUILD_START=$(date +%s)
apptainer build --fakeroot --sandbox "$SANDBOX" "$IMG" \
    > "$REPORT/a08-$JOB-build.log" 2>&1
BUILD_RC=$?
BUILD_END=$(date +%s)
echo "[$(date +%H:%M:%S)] build rc=$BUILD_RC elapsed=$((BUILD_END-BUILD_START))s"

if [ "$BUILD_RC" -ne 0 ]; then
    echo "[$(date +%H:%M:%S)] FATAL: sandbox build failed; see a08-$JOB-build.log"
    exit "$BUILD_RC"
fi

# --- 3. Container probe: toolchain / libc / libstdc++ ------------------------
# The venv site-packages (Q4SP) is compiled for CPython 3.10, so the audit runs
# under the host-provided 3.10.22 interpreter (bind-mounted), not the image's
# conda python3.11. Probe records both for the record.
echo "[$(date +%H:%M:%S)] container probe"
apptainer exec --cleanenv --bind /public/home/ac9nhstknb "$SANDBOX" \
    bash -c "ldd --version | head -1; echo -n 'image python3: '; python3 -V; echo -n 'q4py 3.10: '; '$Q4PY' -V; ls /usr/lib/x86_64-linux-gnu/libstdc++* 2>/dev/null; echo GLIBCXX:; strings /usr/lib/x86_64-linux-gnu/libstdc++.so.6 2>/dev/null | grep GLIBCXX_3.4.30 || echo 'GLIBCXX_3.4.30 NOT FOUND'" \
    > "$REPORT/a08-$JOB-probe.log" 2>&1
echo "[$(date +%H:%M:%S)] probe rc=$?"
cat "$REPORT/a08-$JOB-probe.log"

# --- 4. Container interpreter audit (single exec, no loop) -------------------
echo "[$(date +%H:%M:%S)] container audit (q4py 3.10)"
apptainer exec --cleanenv --bind /public/home/ac9nhstknb "$SANDBOX" \
    env TRITON_INTERPRET=1 PYTHONPATH="$Q4SP:$REPO/acceptance" \
    AUDIT_LABEL=container AUDIT_JSON="$REPORT/triton_coverage.json" \
    AUDIT_MD="$REPORT/triton_coverage.md" \
    "$Q4PY" "$REPO/acceptance/ops_cpu/triton_interpret_audit.py" \
    > "$REPORT/a08-$JOB-container.log" 2>&1
echo "[$(date +%H:%M:%S)] container audit rc=$?"
cat "$REPORT/a08-$JOB-container.log"

rm -rf "$SANDBOX"
echo "[$(date +%H:%M:%S)] done"
