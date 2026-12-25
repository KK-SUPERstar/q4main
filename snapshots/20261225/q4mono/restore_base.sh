#!/bin/bash
set -uo pipefail
B=/public/home/libaibai2/q4ablation/base1220
E=/public/home/libaibai2/q4ablation/exp_mono_prod
source /tmp/q4env.sh >/dev/null 2>&1 || true
echo "[restore] stopping exp 8118"
Q4_RUNS=$E/runs Q4_PORT=8118 $E/stop.sh > /tmp/stop_exp8118.log 2>&1 || true
sleep 3
unset Q4_MONO_MODE Q4_MONO_SEGMENTS Q4_MONO_SPLIT_LIB Q4_MONO_HYBRID_MAX_M Q4_LEDGER_DIR Q4_LEDGER_PROF Q4_RUNTIME_CTRL Q4_RUNTIME_SNAPSHOT_JSON Q4_HC_DOWN_MODULAR Q4_HIP_BUILD Q4_FUSED_B Q4_MOE_B Q4_GEMV_V5 Q4_HC_HIP_CANDIDATE Q4_HC_DOWN Q4_PINS_EXTRA Q4_TRITON_CACHE_DIR Q4_RUNS Q4_PORT Q4_HOST
export Q4_PORT=8117 Q4_RUNS=$B/runs
cd $B
nohup ./start.sh > /tmp/start_base8117_restore.log 2>&1 < /dev/null &
echo "[restore] launched base1220 port=8117 pid=$!"
cat /tmp/start_base8117_restore.log
