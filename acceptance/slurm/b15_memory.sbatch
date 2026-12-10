#!/bin/bash
#SBATCH --job-name=q4-b15-memory
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --gres=none
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/b15-%j.log
#SBATCH --error=/public/home/ac9nhstknb/q4main/acceptance/reports/b15-%j.log

# B15-B26: CPU-only unit tests for the VRAM budget model (acceptance/memory).
#
# No accelerator is requested (--gres=none): this job only exercises pure-Python
# arithmetic on CPU. It does not load weights, open a device, connect to [REDACTED_PORT],
# or start vLLM. One Slurm job only; the suite under acceptance/memory/tests is
# collected in a single pytest run.

set -o pipefail

REPO=/public/home/ac9nhstknb/q4main
PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
SP=/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
REPORT="$REPO/acceptance/reports"
JOB="${SLURM_JOB_ID:-manual}"

mkdir -p "$REPORT"
export PYTHONPATH="$REPO:$SP:$REPO/acceptance"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

log() { echo "[$(date +%H:%M:%S)] $*"; }

log "job=$JOB host=$(hostname) cpus=$SLURM_CPUS_PER_TASK mem=$SLURM_MEM_PER_NODE gres=${SLURM_JOB_GRES:-none}"
log "python=$($PY -V 2>&1)"

# Sanity: the budget model CLI must run and print a self-consistent table.
log "budget model dry run:"
"$PY" -m acceptance.memory.budget || exit 1

# Unit tests: budget boundary (under/over gate, extreme context, KV linearity,
# sharding, engram offload).
log "pytest start"
"$PY" -m pytest -q --no-header -p no:cacheprovider \
    "$REPO/acceptance/memory/tests" \
    > "$REPORT/b15-$JOB.pytest.log" 2>&1
rc=$?

# Extract PASS/FAIL/SKIP counts from the pytest summary line. Match both the
# banner form ("= 10 passed, 2 failed =") and the plain -q form
# ("10 passed in 0.27s").
SUMMARY=$(grep -E "passed|failed|error|skipped" "$REPORT/b15-$JOB.pytest.log" | tail -1)
PASSED=$(echo "$SUMMARY" | grep -oE "[0-9]+ passed"  | grep -oE "[0-9]+" || echo 0)
FAILED=$(echo "$SUMMARY" | grep -oE "[0-9]+ failed"  | grep -oE "[0-9]+" || echo 0)
ERRORS=$(echo "$SUMMARY" | grep -oE "[0-9]+ error"   | grep -oE "[0-9]+" || echo 0)
SKIPPED=$(echo "$SUMMARY" | grep -oE "[0-9]+ skipped" | grep -oE "[0-9]+" || echo 0)
[ -z "$PASSED" ] && PASSED=0
[ -z "$FAILED" ] && FAILED=0
[ -z "$ERRORS" ] && ERRORS=0
[ -z "$SKIPPED" ] && SKIPPED=0

{
    echo "job_id=$JOB"
    echo "host=$(hostname)"
    echo "partition=${SLURM_JOB_PARTITION:-n/a}"
    echo "cpus=${SLURM_CPUS_PER_TASK:-n/a} mem=${SLURM_MEM_PER_NODE:-n/a} gres=${SLURM_JOB_GRES:-none}"
    echo "python=$($PY -V 2>&1)"
    echo "pytest_rc=$rc"
    echo "PASS=$PASSED FAIL=$FAILED ERROR=$ERRORS SKIP=$SKIPPED"
    echo "summary=$SUMMARY"
} | tee "$REPORT/b15-$JOB.summary.txt"

log "pytest rc=$rc PASS=$PASSED FAIL=$FAILED ERROR=$ERRORS SKIP=$SKIPPED"

if [ "$rc" -ne 0 ]; then
    log "RESULT: FAIL"
    exit 1
fi
log "RESULT: PASS"
exit 0
