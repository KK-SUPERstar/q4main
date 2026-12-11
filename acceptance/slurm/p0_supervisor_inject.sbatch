#!/bin/bash
#SBATCH --job-name=q4-p0-supervisor-inject
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/p0-inject-%j.out

# P0.3: 100 concurrent fault-injection rounds, no GPU involved.
#
# Each round runs three children at once - one that dies of SIGSEGV after
# ignoring SIGTERM, one that never ends, one that exits cleanly - while
# background threads keep the CPUs busy. The recorded cause must be the child's
# own signal for the crash, our SIGKILL for the hung one, and nothing for the
# clean one. Contention is the whole point: with an idle box the escalation
# window never races anything.

set -uo pipefail
cd /public/home/ac9nhstknb/q4main
echo "job=$SLURM_JOB_ID node=$(hostname) git_sha=$(git rev-parse --short HEAD) at=$(date -Iseconds)"

source tools/activate_q4env.sh

OUT=acceptance/reports/p0-inject-${SLURM_JOB_ID}.json

echo "== unit cases first =="
$Q4PY acceptance/g0g9/checks/test_supervisor_escalation.py; UNIT=$?
echo "unit_rc=$UNIT"

echo "== 100 concurrent rounds =="
$Q4PY acceptance/g0g9/checks/fault_injection.py \
  --rounds 100 --concurrency 8 --timeout 0.2 --load 2 --out "$OUT"
INJECT=$?

echo "@@RESULT unit=$UNIT inject=$INJECT"
if [ "$UNIT" -eq 0 ] && [ "$INJECT" -eq 0 ]; then
  echo "VERDICT: SUPERVISOR_ESCALATION_100_ROUNDS_PASS"
else
  echo "VERDICT: SUPERVISOR_ESCALATION_INCOMPLETE"
fi
echo "== done =="
