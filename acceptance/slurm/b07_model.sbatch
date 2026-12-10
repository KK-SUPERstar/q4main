#!/bin/bash
#SBATCH --job-name=q4-b07-model
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --gres=none
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/b07-%j.log
#SBATCH --error=/public/home/ac9nhstknb/q4main/acceptance/reports/b07-%j.log

# B07-B11: model-side deep validation (structure audit, layer diff, deformations).
#
# CPU-only: --gres=none, no accelerator requested, no connection to [REDACTED_PORT].
# No checkpoint weights are loaded: all tensors are meta-device or seeded random
# numpy. One Slurm job only; the acceptance/model suite runs in a single pytest
# invocation, then the two reports are regenerated from the computed results.

set -o pipefail

REPO=/public/home/ac9nhstknb/q4main
PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
SP=/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
REPORT="$REPO/acceptance/reports"
JOB="${SLURM_JOB_ID:-manual}"

mkdir -p "$REPORT"
# Pull in Q4DTK / Q4PY / Q4SP and the DTK HIP lib dirs (libgalaxyhip.so.5).
source "$REPO/tools/activate_q4env.sh" >/dev/null 2>&1 || true
export PYTHONPATH="$REPO:$SP:$REPO/acceptance"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER=1
# Explicitly bound thread pools so CPU usage can be attributed to these 8 cores.
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8

log() { echo "[$(date +%H:%M:%S)] $*"; }

log "job=$JOB host=$(hostname) cpus=$SLURM_CPUS_PER_TASK mem=$SLURM_MEM_PER_NODE gres=${SLURM_JOB_GRES:-none}"
log "python=$($PY -V 2>&1)"
log "OMP_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$MKL_NUM_THREADS"

# --- pytest: acceptance/model suite -----------------------------------------
log "pytest start"
"$PY" -m pytest -q --no-header -p no:cacheprovider \
    "$REPO/acceptance/model" \
    > "$REPORT/b07-$JOB.pytest.log" 2>&1
rc=$?

SUMMARY=$(grep -E "passed|failed|error|skipped" "$REPORT/b07-$JOB.pytest.log" | tail -1)
PASSED=$(echo "$SUMMARY" | grep -oE "[0-9]+ passed"  | grep -oE "[0-9]+" || echo 0)
FAILED=$(echo "$SUMMARY" | grep -oE "[0-9]+ failed"  | grep -oE "[0-9]+" || echo 0)
ERRORS=$(echo "$SUMMARY" | grep -oE "[0-9]+ error"   | grep -oE "[0-9]+" || echo 0)
SKIPPED=$(echo "$SUMMARY" | grep -oE "[0-9]+ skipped" | grep -oE "[0-9]+" || echo 0)
[ -z "$PASSED" ] && PASSED=0
[ -z "$FAILED" ] && FAILED=0
[ -z "$ERRORS" ] && ERRORS=0
[ -z "$SKIPPED" ] && SKIPPED=0

# --- regenerate reports from the computed results ---------------------------
log "build reports"
"$PY" -m acceptance.model.build_reports \
    --report-dir "$REPORT" --job-id "$JOB" \
    --pytest-summary "$SUMMARY" --json \
    > "$REPORT/b07-$JOB.reports.log" 2>&1
brc=$?

# --- CPU time / resource readback ------------------------------------------
CPU_TIME=$(ps -o cputime= -p $$ 2>/dev/null || echo "n/a")
{
    echo "job_id=$JOB"
    echo "host=$(hostname)"
    echo "partition=${SLURM_JOB_PARTITION:-n/a}"
    echo "cpus=${SLURM_CPUS_PER_TASK:-n/a} mem=${SLURM_MEM_PER_NODE:-n/a} gres=${SLURM_JOB_GRES:-none}"
    echo "python=$($PY -V 2>&1)"
    echo "omp_num_threads=$OMP_NUM_THREADS"
    echo "pytest_rc=$rc"
    echo "PASS=$PASSED FAIL=$FAILED ERROR=$ERRORS SKIP=$SKIPPED"
    echo "summary=$SUMMARY"
    echo "build_reports_rc=$brc"
    echo "cpu_time=$CPU_TIME"
} | tee "$REPORT/b07-$JOB.summary.txt"

log "pytest rc=$rc PASS=$PASSED FAIL=$FAILED ERROR=$ERRORS SKIP=$SKIPPED reports_rc=$brc"

if [ "$rc" -ne 0 ] || [ "$brc" -ne 0 ]; then
    log "RESULT: FAIL"
    exit 1
fi
log "RESULT: PASS"
exit 0
