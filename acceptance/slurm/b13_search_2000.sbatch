#!/bin/bash
#SBATCH --job-name=q4-b13-2000
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --gres=none
#SBATCH --output=/public/home/ac9nhstknb/q4main/acceptance/reports/b13-2000-%j.log

# B13 扩容：在同一 study 上追加 2000 个 trial。断点续跑按 study 全量重算，
# 因此即使作业中途被杀，重跑不会重复已抽过的参数组合。
set -uo pipefail
cd /public/home/ac9nhstknb/q4main
source tools/activate_q4env.sh >/dev/null 2>&1
echo "job=$SLURM_JOB_ID head=$(git rev-parse --short HEAD) at=$(date -Iseconds)"
$Q4PY acceptance/perfsim/b13_search.py \
  --n-trials 2000 \
  --storage sqlite:///acceptance/perfsim/b13_study.db \
  --study b13_decode \
  --results-out acceptance/perfsim/b13_results.json \
  --pareto-out acceptance/perfsim/b13_pareto.json 2>&1 | tail -25
echo "VERDICT: B13_2000_DONE rc=$?"
