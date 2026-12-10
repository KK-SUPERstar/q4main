#!/bin/bash
#SBATCH --job-name=q4-c06-roofline
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --gres=none
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/c06-%j.log
#SBATCH --error=/public/home/ac9nhstknb/q4main/acceptance/reports/c06-%j.log

# C06: offline analytical Roofline model + perf-candidate reproducibility check.
#
# CPU-only: --gres=none is explicit, so the job can only land on a CPU allocation.
# No accelerator is requested, no device is opened, no checkpoint weight is
# loaded, and [REDACTED_PORT] is never touched. Slurm is a build/audit facility only;
# no Slurm call appears in product code.

set -o pipefail

REPO=/public/home/ac9nhstknb/q4main
PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
CHECK_DIR="$REPO/acceptance/checks_roofline"
ROOF_DIR="$REPO/acceptance/roofline"
CAND_DIR="$REPO/acceptance/perf_candidates"
JOB="${SLURM_JOB_ID:-manual}"

mkdir -p "$CHECK_DIR"
cd "$REPO"

# Environment (Q4DTK/Q4PY/Q4SP); this job does not import torch/vllm/device.
# shellcheck source=/dev/null
source tools/activate_q4env.sh >/dev/null 2>&1 || true

echo "[$(date +%H:%M:%S)] job=$JOB host=$(hostname) cpus=${SLURM_CPUS_PER_TASK} mem=${SLURM_MEM_PER_NODE} gres=${SLURM_JOB_GRES:-none}"
echo "[$(date +%H:%M:%S)] HEAD=$(git rev-parse --short HEAD)"
echo "[$(date +%H:%M:%S)] branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)"

start=$(date +%s)

# 1. Regenerate the analytical metrics JSON from the committed script (CPU only).
"$PY" "$ROOF_DIR/roofline_model.py" \
    --json "$CHECK_DIR/roofline_metrics.json" \
    > "$CHECK_DIR/roofline_model.stdout.json" 2> "$CHECK_DIR/roofline_model.err"
rc_model=$?
echo "[$(date +%H:%M:%S)] roofline_model.py rc=$rc_model"

# 2. Static sanity check: parse metrics, verify peaks stay N/A, operator count,
#    and candidate JSON set. No device, no weights.
"$PY" - <<PYEOF
import json, glob, os, sys

repo = "$REPO"
metrics = json.load(open(os.path.join(repo, "acceptance/checks_roofline/roofline_metrics.json")))
rows = metrics["per_card_tp2"]
peaks = metrics["peak_limits"]

errors = []
if peaks["compute_peak"] != "N/A（无公开规格）":
    errors.append("compute_peak must stay N/A（无公开规格）")
if peaks["hbm_bandwidth_peak"] != "N/A（无公开规格）":
    errors.append("hbm_bandwidth_peak must stay N/A（无公开规格）")

# Ten modeled operators are covered (QSA/Softmax list several context lengths).
required = ["MoE grouped GEMM", "Dense GEMM", "GEMV decode", "QSA", "GDN",
            "RMSNorm", "RoPE", "Softmax", "Engram", "MTP"]
joined = " ".join(r["op"] for r in rows)
for name in required:
    if name not in joined:
        errors.append(f"operator missing: {name}")

# Candidates
cand_files = sorted(glob.glob(os.path.join(repo, "acceptance/perf_candidates/C06-*.json")))
if len(cand_files) != 9:
    errors.append(f"expected 9 candidate JSONs, got {len(cand_files)}")
for cf in cand_files:
    c = json.load(open(cf))
    for k in ("id", "rollback", "expected_benefit_direction", "risks"):
        if k not in c:
            errors.append(f"{os.path.basename(cf)} missing {k}")
    if "conditions" not in c["rollback"]:
        errors.append(f"{os.path.basename(cf)} rollback.conditions missing")

print(f"metrics_rows={len(rows)} candidates={len(cand_files)}")
print(f"compute_peak={peaks['compute_peak']}")
print(f"hbm_peak={peaks['hbm_bandwidth_peak']}")
if errors:
    print("FAIL:")
    for e in errors:
        print("  -", e)
    sys.exit(1)
print("PASS: roofline metrics + candidate rollback coverage static check")
PYEOF
rc_check=$?

end=$(date +%s)

{
  echo "job_id=$JOB"
  echo "host=$(hostname)"
  echo "partition=${SLURM_JOB_PARTITION:-n/a}"
  echo "cpus=${SLURM_CPUS_PER_TASK:-n/a} mem=${SLURM_MEM_PER_NODE:-n/a} gres=${SLURM_JOB_GRES:-none}"
  echo "HEAD=$(git rev-parse --short HEAD)"
  echo "rc_model=$rc_model rc_check=$rc_check"
  echo "elapsed=$((end-start))s"
} | tee "$CHECK_DIR/c06-$JOB.summary.txt"

echo "[$(date +%H:%M:%S)] done elapsed=$((end-start))s rc_model=$rc_model rc_check=$rc_check"
[ "$rc_check" -eq 0 ] && exit 0 || exit "$rc_check"
