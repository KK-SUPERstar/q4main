#!/bin/bash
#SBATCH --job-name=q4-b13-10000
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --gres=none
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/b13-10000-%j.log

# B13 第三段：新 study（目标函数已改口径），只继承参数点不继承旧打分。
set -uo pipefail
cd /public/home/ac9nhstknb/q4main
source tools/activate_q4env.sh >/dev/null 2>&1
echo "job=$SLURM_JOB_ID head=$(git rev-parse --short HEAD) at=$(date -Iseconds)"
$Q4PY acceptance/perfsim/b13_search.py \
  --n-trials 10000 \
  --storage sqlite:///acceptance/perfsim/b13_study_v2.db \
  --study b13_decode_v2 \
  --warm-start acceptance/perfsim/b13_warm.json \
  --results-out acceptance/perfsim/b13_v2_results.json \
  --pareto-out acceptance/perfsim/b13_v2_pareto.json 2>&1 | tail -30
echo "VERDICT: B13_10000_DONE rc=$?"
