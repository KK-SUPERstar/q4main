#!/bin/bash
#SBATCH --job-name=q4-b13-optuna
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --gres=none
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/b13-search-%j.log
#SBATCH --error=/public/home/ac9nhstknb/q4main/acceptance/reports/b13-search-%j.log

# B13 自动化性能寻优：optuna + perfsim，纯 CPU。
# 不申请 GPU/DCU（--gres=none），不连 [REDACTED_PORT]，不加载权重；Slurm 仅作批量调度设施。
# SQLite 原生存储（acceptance/perfsim/b13_study.db）支持断点续跑；参数哈希去重。

set -o pipefail

REPO=/public/home/ac9nhstknb/q4main
PY=/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
REPORT="$REPO/acceptance/reports"
PERFSIM="$REPO/acceptance/perfsim"
JOB="${SLURM_JOB_ID:-manual}"

mkdir -p "$REPORT"
cd "$REPO"
source tools/activate_q4env.sh >/dev/null 2>&1

export PYTHONPATH="$REPO:$Q4SP:$REPO/acceptance"
export PYTHONDONTWRITEBYTECODE=1

HEAD=$(git rev-parse --short HEAD)
echo "[$(date +%H:%M:%S)] job=$JOB host=$(hostname) head=$HEAD \
cpus=${SLURM_CPUS_PER_TASK} mem=${SLURM_MEM_PER_NODE} gres=${SLURM_JOB_GRES:-none}"

start=$(date +%s)

echo "=== B13 optuna search (n=500, CPU) ==="
"$PY" "$PERFSIM/b13_search.py" \
    --n-trials 500 \
    --storage "sqlite:///$PERFSIM/b13_study.db" \
    --study b13_decode \
    --results-out "$PERFSIM/b13_results.json" \
    --pareto-out "$PERFSIM/b13_pareto.json" 2>&1 | tee "$REPORT/b13-search-$JOB.out"
rc=${PIPESTATUS[0]}

end=$(date +%s)

"$PY" - <<PYEOF
import json, pathlib
p = pathlib.Path("$PERFSIM/b13_results.json")
if p.exists():
    d = json.loads(p.read_text())
    print(f"job_id=$JOB head=$HEAD elapsed=$((end-start))s rc=$rc")
    print(f"trials={d['n_trials_total']} feasible={d['n_feasible']} "
          f"rejected={d['n_rejected']} duplicate={d['n_duplicate']}")
    b = d.get("best")
    if b:
        print(f"best_tok_s={b['theory_tok_s']} best_ms={b['theory_ms']}")
        print(f"best_params={json.dumps(b['params'], ensure_ascii=False)}")
    print(f"tiers={json.dumps(d['tier_forecast'], ensure_ascii=False)}")
else:
    print(f"job_id=$JOB head=$HEAD elapsed=$((end-start))s rc=$rc RESULTS_MISSING")
PYEOF

echo "[$(date +%H:%M:%S)] done elapsed=$((end-start))s rc=$rc"
exit $rc
