#!/bin/bash
#SBATCH --job-name=q4-b12-emg-mtp
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --gres=none
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/b12-%j.log
#SBATCH --error=/public/home/ac9nhstknb/q4main/acceptance/reports/b12-%j.log

# B12 Engram / B13 MTP / PLE: CPU reference tests + offline gfx936 compile
# audit, one merged CPU job. No accelerator requested (--gres=none), no device
# opened, no model weight loaded, [REDACTED_PORT] never touched. Slurm is a build
# facility only; no Slurm call appears in product code.

set -o pipefail

REPO=/public/home/ac9nhstknb/q4main
PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
REPORT="$REPO/acceptance/reports"
JOB="${SLURM_JOB_ID:-manual}"

export Q4DTK=/public/software/compiler/dtk-26.04
export Q4SP=/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages
mkdir -p "$REPORT"

cd "$REPO"
source tools/activate_q4env.sh

export PYTHONPATH="$REPO:$Q4SP:$REPO/acceptance"
export PYTHONDONTWRITEBYTECODE=1

HEAD=$(git rev-parse --short HEAD)
echo "[$(date +%H:%M:%S)] job=$JOB host=$(hostname) head=$HEAD \
cpus=${SLURM_CPUS_PER_TASK} mem=${SLURM_MEM_PER_NODE} gres=${SLURM_JOB_GRES:-none}"

start=$(date +%s)

# 1. CPU reference tests for Engram / MTP / PLE.
echo "=== [1/3] pytest checks_b12 ==="
"$PY" -m pytest -q --no-header -p no:cacheprovider \
    acceptance/checks_b12/test_engram.py \
    acceptance/checks_b12/test_mtp.py \
    acceptance/checks_b12/test_ple.py \
    2>&1 | tee "$REPORT/b12-$JOB.pytest.log"
rc_pytest=${PIPESTATUS[0]}

# 2. CPU precision / acceptance-rate measurement artifact.
echo "=== [2/3] CPU measure ==="
"$PY" -m acceptance.checks_b12.measure_cpu_b12
rc_measure=$?

# 3. Offline gfx936 compile + ISA audit (device-only front-end, no device open).
echo "=== [3/3] compile audit ==="
"$PY" -m acceptance.checks_b12.compile_audit_b12
rc_audit=$?

end=$(date +%s)

# PASS / FAIL / SKIP tally parsed from the pytest log.
"$PY" - <<PYEOF
import json, re, pathlib
log = pathlib.Path("$REPORT/b12-$JOB.pytest.log").read_text()
passed = sum(int(x) for x in re.findall(r"(\d+) passed", log))
failed = sum(int(x) for x in re.findall(r"(\d+) failed", log))
skipped = sum(int(x) for x in re.findall(r"(\d+) skipped", log))
m = json.load(open("$REPO/acceptance/checks_b12/audit_b12.json"))
s = m["summary"]
print(f"job_id=$JOB head=$HEAD elapsed=$((end-start))s")
print(f"PASS={passed} FAIL={failed} SKIP={skipped}")
print(f"audit sources={s['sources']} ok={s['ok']} failed={s['failed']} "
      f"kernels={s['kernels']} instructions={s['instructions']} "
      f"v_mmac={s['v_mmac']} v_pk_fma={s['v_pk_fma']} v_fma={s['v_fma']} "
      f"v_mac={s['v_mac']}")
print(f"rc_pytest=$rc_pytest rc_measure=$rc_measure rc_audit=$rc_audit")
PYEOF

echo "[$(date +%H:%M:%S)] done elapsed=$((end-start))s rc_pytest=$rc_pytest \
rc_measure=$rc_measure rc_audit=$rc_audit"
exit $rc_pytest
