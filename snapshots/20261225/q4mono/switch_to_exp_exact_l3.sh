#!/bin/bash
set -uo pipefail
B=/public/home/libaibai2/q4ablation/base1220
E=/public/home/libaibai2/q4ablation/exp_mono_prod
F=/workspace/q4mono/prod_mono_1225/frozen_exact_l3
source /tmp/q4env.sh >/dev/null 2>&1 || true
echo "[switch] stopping base 8117"
Q4_RUNS=$B/runs Q4_PORT=8117 $B/stop.sh > /tmp/stop_base8117.log 2>&1 || true
Q4_RUNS=/public/home/libaibai2/q4ablation/exp_mono_prod/runs Q4_PORT=8118 /public/home/libaibai2/q4ablation/exp_mono_prod/stop.sh > /tmp/stop_exp8118.log 2>&1 || true
sleep 3
unset Q4_MONO_MODE Q4_MONO_SEGMENTS Q4_MONO_SPLIT_LIB Q4_LEDGER_DIR Q4_LEDGER_PROF Q4_RUNTIME_CTRL Q4_RUNTIME_SNAPSHOT_JSON Q4_HC_DOWN_MODULAR Q4_HIP_BUILD Q4_FUSED_B Q4_MOE_B Q4_GEMV_V5 Q4_HC_HIP_CANDIDATE Q4_HC_DOWN Q4_PINS_EXTRA Q4_TRITON_CACHE_DIR Q4_RUNS Q4_PORT Q4_HOST Q4_MONO_DUMP_DIR Q4_MONO_DUMP_N
export Q4_PORT=8118 Q4_RUNS=$E/runs Q4_HOST=127.0.0.1
export Q4_MONO_MODE=hybrid Q4_MONO_SEGMENTS=moe Q4_MONO_SPLIT_LIB=$F/libq4layersplit_moex6.so Q4_MONO_HYBRID_MAX_M=4
(cd $F && sha256sum -c SHA256SUMS) || { echo "FROZEN_HASH_FAIL"; exit 30; }
rm -rf $E/runs; mkdir -p $E/runs
cd $E
nohup ./start.sh > /tmp/start_expmono.log 2>&1 < /dev/null &
echo "[switch] launched exp_mono_prod port=8118 pid=$!"
cat /tmp/start_expmono.log
