#!/bin/bash
#SBATCH --job-name=q4-a05-instr
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:30:00
#SBATCH --gres=none
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/a05-slurm-%j.log
#SBATCH --error=/public/home/ac9nhstknb/q4main/acceptance/reports/a05-slurm-%j.log

# A05 explicit-bootstrap instrumentation + spawn audit CPU regression.
#
# CPU-only by construction: --gres=none, no accelerator is requested, no model
# weights are loaded, nothing touches [REDACTED_PORT]. The real vLLM worker module
# cannot be imported on a CPU node; its wrap is proven against a stand-in
# package and remains pending a real card.

set -o pipefail

REPO=/public/home/ac9nhstknb/q4main
PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
SP=/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
REPORT="$REPO/acceptance/reports"
CHECKS="$REPO/acceptance/g0g9/checks"
TESTS="$REPO/acceptance/g0g9/tests"
JOB="${SLURM_JOB_ID:-manual}"

# Source the q4 runtime so DTK/HIP libs are on LD_LIBRARY_PATH; the worker
# probe imports torch at module load, which needs libgalaxyhip.so.5. This is
# still CPU-only: no accelerator is requested and no weights are loaded.
source "$REPO/tools/activate_q4env.sh" >/dev/null 2>&1

mkdir -p "$REPORT"
export PYTHONPATH="$REPO:$SP:$REPO/acceptance"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

log() { echo "[$(date +%H:%M:%S)] $*"; }

log "job=$JOB host=$(hostname) python=$("$PY" -V 2>&1)"
log "slurm: partition=${SLURM_JOB_PARTITION} cpus=${SLURM_CPUS_PER_TASK} mem=${SLURM_MEM_PER_NODE} gres=${SLURM_JOB_GRES:-none}"

t0=$(date +%s)

# My A05 scenario/entry-param file plus the CPU-safe g0g9 regression set.
# test_a10_fault_replay.py is another agent's in-flight WIP with a cross-file
# ordering issue; it is outside A05 scope and is ignored here.
"$PY" -m pytest -q --no-header -p no:cacheprovider \
    --junitxml="$REPORT/a05-junit-$JOB.xml" \
    --ignore="$TESTS/test_a10_fault_replay.py" \
    "$CHECKS" "$TESTS" > "$REPORT/a05-pytest-$JOB.log" 2>&1
rc=$?

t1=$(date +%s)
line=$(grep -E "=+ .*(passed|failed|error|skipped).* =+$" "$REPORT/a05-pytest-$JOB.log" | tail -1)
log "pytest rc=$rc elapsed=$((t1-t0))s ${line:-(no summary line)}"

# Count PASS / FAIL / SKIP straight from the junit XML so the report carries
# machine-readable numbers, not a grep of prose.
"$PY" - <<PYEOF
import xml.etree.ElementTree as ET
tree = ET.parse("$REPORT/a05-junit-$JOB.xml")
root = tree.getroot()
suites = root.findall("testsuite") or [root]
tests = failures = errors = skipped = 0
for s in suites:
    tests += int(s.get("tests", 0))
    failures += int(s.get("failures", 0))
    errors += int(s.get("errors", 0))
    skipped += int(s.get("skipped", 0))
passed = tests - failures - errors - skipped
print(f"PASS={passed} FAIL={failures} ERROR={errors} SKIP={skipped} TOTAL={tests}")
with open("$REPORT/a05-summary-$JOB.txt", "w") as f:
    f.write("job_id=$JOB\n")
    f.write("host=$(hostname)\n")
    f.write("partition=${SLURM_JOB_PARTITION:-n/a}\n")
    f.write("cpus=${SLURM_CPUS_PER_TASK:-n/a} mem=${SLURM_MEM_PER_NODE:-n/a} gres=${SLURM_JOB_GRES:-none}\n")
    f.write("elapsed=$((t1-t0))s\n")
    f.write(f"PASS={passed} FAIL={failures} ERROR={errors} SKIP={skipped} TOTAL={tests}\n")
PYEOF

cat "$REPORT/a05-summary-$JOB.txt"

if [ "$rc" -ne 0 ]; then
    log "RESULT: FAIL (pytest rc=$rc)"
    exit 1
fi
log "RESULT: PASS"
exit 0
