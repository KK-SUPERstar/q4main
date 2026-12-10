#!/bin/bash
#SBATCH --job-name=g_gate
#SBATCH --partition=[REDACTED_CLUSTER]
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --gres=none
#SBATCH --output=acceptance/reports/g_gate/slurm-%j.log
#
# g_gate 一键验收作业模板（未来授权真机窗口使用）。
#
# !! 本轮（脚本编写 + dry-run）禁止提交本作业；保持 --gres=none。
# !! 真机窗口开启前：
#   1. 放开下方 DCU 资源申请段（按账号实际 gres 名称填写）；
#   2. 复核 runbook 前置条件 17 项与固定口径（BF16 / TP2 / 权重 / 长度）；
#   3. 日志与报告落盘到 acceptance/reports/g_gate/，台账回填 Job ID / HEAD。
#
# --- 未来真机窗口的资源申请（当前保持注释）---
# #SBATCH --gres=DCU:2
# #SBATCH --nodes=1
# #SBATCH --ntasks=1

set -u
REPO=/public/home/ac9nhstknb/q4main
cd "$REPO" || exit 2

set +eu
# shellcheck disable=SC1091
source tools/activate_q4env.sh >/dev/null 2>&1
set +eu

export Q4MAIN="$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

echo "[g_gate sbatch] job=${SLURM_JOB_ID:-N/A} partition=${SLURM_JOB_PARTITION:-N/A} \
cpus=${SLURM_CPUS_PER_TASK:-N/A} nodes=${SLURM_JOB_NODELIST:-N/A}"
echo "[g_gate sbatch] HEAD=$(git rev-parse --short HEAD)"
echo "[g_gate sbatch] start=$(date -Is)"

# 真机窗口：去掉 --dry-run；先 G0-G9 全量，再由 perf 采集并发/稳定性/MTP。
"$Q4PY" -m acceptance.tools.g_gate.g_gate --repo "$REPO" "$@"
RC=$?

echo "[g_gate sbatch] end=$(date -Is) rc=$RC"
exit $RC
