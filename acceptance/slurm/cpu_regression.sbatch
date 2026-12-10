#!/bin/bash
#SBATCH --job-name=q4-cpu-regress
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --gres=none
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/slurm-%j.log
#SBATCH --error=/public/home/ac9nhstknb/q4main/acceptance/reports/slurm-%j.log

# CPU-only regression for the Runtime fault-management work.
#
# This job never asks for an accelerator: --gres=none is explicit so it can
# only ever land on a CPU allocation, even though the partition's nodes carry
# dcu:Hygon:8. Nothing here loads model weights, touches [REDACTED_PORT], or starts vLLM.

set -o pipefail

REPO=/public/home/ac9nhstknb/q4main
PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
SP=/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
CHECKS="$REPO/acceptance/g0g9/checks"
OPS_CPU="$REPO/acceptance/ops_cpu"
REPORT="$REPO/acceptance/reports"
JOB="${SLURM_JOB_ID:-manual}"

mkdir -p "$REPORT"
export PYTHONPATH="$REPO:$SP:$REPO/acceptance"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

log() { echo "[$(date +%H:%M:%S)] $*"; }
FAILS=0
declare -a ROUNDS

orphans() {
    ps -eo pid,ppid,etime,cmd \
      | awk '/fake_worker\.py --mode|fake_enginecore\.py --scenario/ && !/awk/' \
      | sed 's/^/    ORPHAN /'
}

orphan_count() {
    ps -eo cmd | awk '/fake_worker\.py --mode|fake_enginecore\.py --scenario/ && !/awk/' | wc -l
}

run_round() {
    local n="$1"
    log "round $n: start"
    local t0 t1 rc line
    t0=$(date +%s)
    "$PY" -m pytest -v --no-header -p no:cacheprovider \
        --junitxml="$REPORT/junit-round$n.xml" \
        "$CHECKS" "$OPS_CPU" > "$REPORT/pytest-round$n.log" 2>&1
    rc=$?
    t1=$(date +%s)
    line=$(grep -E "=+ .*(passed|failed|error).* =+$" "$REPORT/pytest-round$n.log" | tail -1)
    log "round $n: rc=$rc elapsed=$((t1-t0))s ${line:-(no summary line)}"
    log "round $n: orphans=$(orphan_count)"
    orphans
    grep -E "^(FAILED|ERROR)" "$REPORT/pytest-round$n.log" | sed 's/^/    /'
    ROUNDS+=("round$n rc=$rc elapsed=$((t1-t0))s orphans=$(orphan_count)")
    if [ "$rc" -ne 0 ]; then FAILS=$((FAILS+1)); fi
    sleep 1
}

run_concurrent() {
    log "concurrent: 4 disjoint subsets at once"
    local t0 t1
    t0=$(date +%s)
    "$PY" -m pytest -q --no-header -p no:cacheprovider \
        "$CHECKS/test_cleanup_safety.py" > "$REPORT/conc-cleanup.log" 2>&1 &
    local pa=$!
    "$PY" -m pytest -q --no-header -p no:cacheprovider \
        "$CHECKS/test_proc_supervisor.py" > "$REPORT/conc-supervisor.log" 2>&1 &
    local pb=$!
    "$PY" -m pytest -q --no-header -p no:cacheprovider \
        "$CHECKS/test_proc_registry.py" "$CHECKS/test_gpu_gate.py" > "$REPORT/conc-registry.log" 2>&1 &
    local pc=$!
    "$PY" -m pytest -q --no-header -p no:cacheprovider \
        "$CHECKS/test_crash_guard.py" > "$REPORT/conc-crash.log" 2>&1 &
    local pd=$!
    wait $pa; local ra=$?
    wait $pb; local rb=$?
    wait $pc; local rc2=$?
    wait $pd; local rd=$?
    t1=$(date +%s)
    log "concurrent: cleanup=$ra supervisor=$rb registry=$rc2 crash=$rd elapsed=$((t1-t0))s"
    log "concurrent: orphans=$(orphan_count)"
    orphans
    local bad=0
    for r in $ra $rb $rc2 $rd; do [ "$r" -ne 0 ] && bad=$((bad+1)); done
    ROUNDS+=("concurrent bad=$bad/4 (cleanup=$ra supervisor=$rb registry=$rc2 crash=$rd) elapsed=$((t1-t0))s orphans=$(orphan_count)")
    if [ "$bad" -ne 0 ]; then FAILS=$((FAILS+1)); fi
}

run_injection() {
    log "injection: repeat signal-path subset 3x"
    local i rc t0 t1
    for i in 1 2 3; do
        t0=$(date +%s)
        "$PY" -m pytest -q --no-header -p no:cacheprovider \
            "$CHECKS/test_proc_supervisor.py" -k "sigterm or sigkill or sigsegv or exception" \
            > "$REPORT/inject-$i.log" 2>&1
        rc=$?
        t1=$(date +%s)
        log "injection $i: rc=$rc elapsed=$((t1-t0))s orphans=$(orphan_count)"
        ROUNDS+=("injection$i rc=$rc elapsed=$((t1-t0))s")
        if [ "$rc" -ne 0 ]; then FAILS=$((FAILS+1)); fi
    done
}

main() {
    log "job=$JOB host=$(hostname) nproc=$(nproc) python=$("$PY" -V 2>&1)"
    log "slurm: partition=$SLURM_JOB_PARTITION cpus=$SLURM_CPUS_PER_TASK mem=$SLURM_MEM_PER_NODE gres=${SLURM_JOB_GRES:-none}"
    log "modules: $(module list 2>&1 | tr '\n' ' ' | head -c 200)"

    local t0 t1
    t0=$(date +%s)

    run_round 1
    run_round 2
    run_round 3
    run_concurrent
    run_concurrent
    run_concurrent
    run_injection

    t1=$(date +%s)

    log "core files in repo: $(find "$REPO" -maxdepth 2 -name 'core.*' -newermt '-2 hours' 2>/dev/null | wc -l)"
    log "final orphans=$(orphan_count)"
    orphans

    {
        echo "job_id=$JOB"
        echo "host=$(hostname)"
        echo "partition=${SLURM_JOB_PARTITION:-n/a}"
        echo "cpus=${SLURM_CPUS_PER_TASK:-n/a} mem=${SLURM_MEM_PER_NODE:-n/a} gres=${SLURM_JOB_GRES:-none}"
        echo "python=$("$PY" -V 2>&1)"
        echo "elapsed_total=$((t1-t0))s"
        echo "suites_with_failures=$FAILS"
        echo "final_orphans=$(orphan_count)"
        echo "---"
        printf '%s\n' "${ROUNDS[@]}"
    } > "$REPORT/summary-$JOB.txt"

    log "summary written to $REPORT/summary-$JOB.txt"
    cat "$REPORT/summary-$JOB.txt"

    if [ "$FAILS" -ne 0 ]; then
        log "RESULT: FAIL ($FAILS suite(s) with failures)"
        exit 1
    fi
    log "RESULT: PASS (all suites clean, no orphans)"
    exit 0
}

main
