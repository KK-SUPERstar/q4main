#!/bin/bash
#SBATCH --job-name=q4-a06-hsaco
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --gres=none
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/a06-%j.log
#SBATCH --error=/public/home/ac9nhstknb/q4main/acceptance/reports/a06-%j.log

# A06: full HSACO compilation + gfx936 MFMA/ISA audit, one merged CPU job.
#
# All 24 operator sources plus the two audit probes are compiled, lowered,
# packaged and disassembled here. No accelerator is requested (--gres=none),
# no device is opened, no model weight is loaded, and [REDACTED_PORT] is never touched.
# Slurm is a build facility only; no Slurm call appears in product code.

set -o pipefail

REPO=/public/home/ac9nhstknb/q4main
PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
REPORT="$REPO/acceptance/reports"
EVID="$REPO/acceptance/evidence/hsaco_gfx936"
JOB="${SLURM_JOB_ID:-manual}"

export Q4DTK=/public/software/compiler/dtk-26.04
mkdir -p "$REPORT" "$EVID"

echo "[$(date +%H:%M:%S)] job=$JOB host=$(hostname) cpus=${SLURM_CPUS_PER_TASK} mem=${SLURM_MEM_PER_NODE} gres=${SLURM_JOB_GRES:-none}"
echo "[$(date +%H:%M:%S)] dtk=$Q4DTK"

start=$(date +%s)

# 1. Main HSACO build + ISA audit over the 24 sources.
echo "=== [1/3] hsaco audit ==="
"$PY" "$REPO/acceptance/gpu_offline/a06_hsaco_audit.py" \
    > "$REPORT/a06-$JOB.manifest.json" 2> "$REPORT/a06-$JOB.audit.summary.txt"
rc_audit=$?
cat "$REPORT/a06-$JOB.audit.summary.txt"

# 2. MC/MCA feature evidence (MFMA accept/reject, scheduling model).
echo "=== [2/3] mc/mca probe ==="
bash "$REPO/acceptance/gpu_offline/a06_mfma_probe.sh"
rc_probe=$?

# 3. DCU-native MMAC builtin probe.
echo "=== [3/3] mmac builtin probe ==="
"$PY" "$REPO/acceptance/gpu_offline/a06_mmac_probe.py" \
    > "$REPORT/a06-$JOB.mmac.json" 2> "$REPORT/a06-$JOB.mmac.err"
rc_mmac=$?

end=$(date +%s)

# PASS / FAIL / SKIP tally from the manifest.
"$PY" - <<PYEOF
import json, pathlib
m = json.load(open("$REPORT/hsaco_manifest.json"))
s = m["summary"]
print("job_id=$JOB")
print(f"elapsed=$((end-start))s")
print(f"PASS={s['hsaco_ok']} FAIL={s['failed']} SKIP(host_only)={s['host_only']}")
print(f"kernels={s['kernels']} instructions={s['instructions']} "
      f"v_mfma={s['v_mfma']} v_mmac={s['v_mmac']} v_fma={s['v_fma']} "
      f"v_mac={s['v_mac']} v_pk_fma={s['v_pk_fma']} v_dot={s['v_dot']}")
print(f"rc_audit=$rc_audit rc_probe=$rc_probe rc_mmac=$rc_mmac")
PYEOF

echo "[$(date +%H:%M:%S)] done elapsed=$((end-start))s rc_audit=$rc_audit rc_probe=$rc_probe rc_mmac=$rc_mmac"
# Audit failures are reported in the manifest; do not hide a real breakage.
exit $rc_audit
