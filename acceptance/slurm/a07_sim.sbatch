#!/bin/bash
#SBATCH --job-name=q4-a07-a08
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --gres=none
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/a07-%j.log
#SBATCH --error=/public/home/ac9nhstknb/q4main/acceptance/reports/a07-%j.log

# A07 runtime behaviour simulation + A08 Triton interpreter coverage audit.
#
# CPU-only research facility: no accelerator is requested (--gres=none), no
# device is opened, no model weight is loaded. The simulator is a CPU stand-in
# and an interpreter pass is NOT a GPU kernel validation (see
# acceptance/reports/runtime_sim_audit.md and triton_coverage.md).

set -o pipefail

REPO=/public/home/ac9nhstknb/q4main
PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
REPORT="$REPO/acceptance/reports"
JOB="${SLURM_JOB_ID:-manual}"
export Q4DTK=/public/software/compiler/dtk-26.04

mkdir -p "$REPORT"
WORK="$HOME/a07-$JOB"
rm -rf "$WORK"; mkdir -p "$WORK"

echo "[$(date +%H:%M:%S)] job=$JOB host=$(hostname) cpus=$SLURM_CPUS_PER_TASK mem=$SLURM_MEM_PER_NODE"

cd "$REPO"
# shellcheck disable=SC1091
source tools/activate_q4env.sh >/dev/null 2>&1
export PYTHONPATH="$REPO:$Q4SP:$REPO/acceptance"
export PYTHONDONTWRITEBYTECODE=1
export TRITON_INTERPRET=1

# --- A08: regenerate the Triton interpreter coverage table on this node ------
echo "[$(date +%H:%M:%S)] triton interpreter audit"
"$PY" acceptance/ops_cpu/triton_interpret_audit.py \
    > "$REPORT/a07-$JOB-triton-audit.log" 2>&1
echo "[$(date +%H:%M:%S)] triton audit rc=$?"

# --- A07 + A08 pytest suite (CPU only) ---------------------------------------
echo "[$(date +%H:%M:%S)] pytest: runtime sim + ops_cpu"
"$PY" -m pytest -q --no-header -p no:cacheprovider \
    acceptance/g0g9/checks/test_runtime_sim.py \
    acceptance/ops_cpu/ \
    --junitxml="$REPORT/a07-$JOB-junit.xml" \
    2> "$REPORT/a07-$JOB-pytest.err" | tee "$REPORT/a07-$JOB-pytest.log"
RC=${PIPESTATUS[0]}

# --- machine-readable tally ---------------------------------------------------
"$PY" - "$REPORT/a07-$JOB-junit.xml" "$REPORT/a07-$JOB-counts.json" <<'PY'
import json, sys, xml.etree.ElementTree as ET
junit, out = sys.argv[1], sys.argv[2]
tree = ET.parse(junit)
suite = tree.getroot().find("testsuite") or tree.getroot()
tests = int(suite.get("tests", 0))
failures = int(suite.get("failures", 0))
errors = int(suite.get("errors", 0))
skipped = int(suite.get("skipped", 0))
passed = tests - failures - errors - skipped
json.dump({
    "tests": tests, "passed": passed, "failures": failures,
    "errors": errors, "skipped": skipped,
}, open(out, "w"), indent=2)
print(f"[counts] total={tests} passed={passed} failures={failures} "
      f"errors={errors} skipped={skipped}")
PY

echo "[$(date +%H:%M:%S)] rc=$RC"
rm -rf "$WORK"
exit "$RC"
