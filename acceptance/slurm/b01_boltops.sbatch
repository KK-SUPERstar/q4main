#!/bin/bash
#SBATCH --job-name=q4-b01-boltops
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=none
#SBATCH --time=00:40:00
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/b01-boltops-%j.out
#SBATCH --error=/public/home/ac9nhstknb/q4main/acceptance/reports/b01-boltops-%j.out

# B01 BoltOPs integration acceptance.
# CPU-only research facility: --gres=none, no accelerator requested, no model
# weights loaded, no connection to [REDACTED_PORT]. Offline compile only; numerics are
# deferred to the "待 16GB 卡验证" list.

set -o pipefail

REPO=/public/home/ac9nhstknb/q4main
PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
SP=/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
VENV=/public/home/ac9nhstknb/qwen4_vllm/venv310
DTK=/public/software/compiler/dtk-26.04
REPORT="$REPO/acceptance/reports"
JOB="${SLURM_JOB_ID:-manual}"

mkdir -p "$REPORT"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

log() { echo "[$(date +%H:%M:%S)] $*"; }

cd "$REPO"
SHA=$(git rev-parse --short HEAD)
FULL=$(git rev-parse HEAD)
log "git_sha=$SHA"
log "git_head=$FULL"
log "job=$JOB host=$(hostname) partition=${SLURM_JOB_PARTITION:-n/a} cpus=${SLURM_CPUS_PER_TASK:-n/a} mem=${SLURM_MEM_PER_NODE:-n/a} gres=${SLURM_JOB_GRES:-none}"

# --- 1) static dispatch + vendor tests (no torch / GPU) -------------------
log "pytest: static dispatch + vendor checks"
export PYTHONPATH="$REPO:$REPO/runtime:$REPO/third_party/boltops:$SP"
"$PY" -m pytest -q --no-header -p no:cacheprovider \
    --junitxml="$REPORT/b01-$JOB-junit.xml" \
    "$REPO/acceptance/checks_boltops" > "$REPORT/b01-$JOB-pytest.log" 2>&1
PYRC=$?
line=$(grep -E "=+ .*(passed|failed|error|skipped).* =+$" "$REPORT/b01-$JOB-pytest.log" | tail -1)
log "pytest rc=$PYRC ${line:-(no summary line)}"

# --- 2) offline compile probe inside apptainer (glibc 2.35, no GPU) ------
log "loading apptainer module"
module load apps/apptainer/1.3.4 || true
export APPTAINER_TMPDIR=/tmp/atmp-b01-$JOB
export APPTAINER_CACHEDIR=$APPTAINER_TMPDIR
mkdir -p "$APPTAINER_TMPDIR"

IMG=/public/software/VersionHub/af3/ai4s-af3_dtk25042.sif
SANDBOX=/tmp/q4b01-$JOB
log "one-time sandbox unpack: $SANDBOX"
apptainer build --sandbox "$SANDBOX" "$IMG"

# Load DTK env on the host side so LD_LIBRARY_PATH carries into the container.
source "$REPO/tools/activate_q4env.sh" >/dev/null 2>&1
set +u
. "$DTK/env.sh" >/dev/null 2>&1
set -u

export Q4_BOLTOPS_REPORT="$REPORT/boltops-offline-$JOB.json"
apptainer exec \
    --bind "$VENV","$DTK","$REPO","/public/home/ac9nhstknb/.q4lib","/public/home/ac9nhstknb/.q4py" \
    "$SANDBOX" \
    env ROCM_PATH="$DTK" \
        TRITON_HIP_CLANG_PATH="$DTK/llvm/bin/clang" \
        TRITON_MUSA_LLD_PATH="$DTK/llvm/bin/lld" \
        PYTHONPATH="$REPO/third_party/boltops:$SP" \
        Q4_BOLTOPS_REPORT="$Q4_BOLTOPS_REPORT" \
    "$VENV/bin/python3" "$REPO/acceptance/checks_boltops/boltops_offline_probe.py"
PROBE_RC=$?

rm -rf "$SANDBOX" "$APPTAINER_TMPDIR"

# --- summary --------------------------------------------------------------
{
    echo "job_id=$JOB"
    echo "git_sha=$SHA"
    echo "git_head=$FULL"
    echo "host=$(hostname)"
    echo "partition=${SLURM_JOB_PARTITION:-n/a}"
    echo "cpus=${SLURM_CPUS_PER_TASK:-n/a} mem=${SLURM_MEM_PER_NODE:-n/a} gres=${SLURM_JOB_GRES:-none}"
    echo "pytest_rc=$PYRC"
    echo "pytest_summary=$line"
    echo "probe_rc=$PROBE_RC"
    echo "offline_report=$Q4_BOLTOPS_REPORT"
} > "$REPORT/b01-$JOB-summary.txt"

log "summary written to $REPORT/b01-$JOB-summary.txt"
cat "$REPORT/b01-$JOB-summary.txt"

if [ "$PYRC" -ne 0 ]; then
    log "RESULT: FAIL (pytest rc=$PYRC)"
    exit 1
fi
log "RESULT: PASS"
exit 0
