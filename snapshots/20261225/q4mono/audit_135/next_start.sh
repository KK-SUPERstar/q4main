#!/bin/bash
set -e
R=/root/private_data/q4-release-dist/q4-release
SP=$R/q4home/qwen4_vllm/venv310/lib/python3.10/site-packages
S=$R/app/tools/cluster_shim
P=/public/home/[REDACTED_USER]/q4prep/next_patch; Q=/public/home/[REDACTED_USER]/q4prep
cp $Q/runs/server.log $Q/runs/server_moeb_tp2_v1.log 2>/dev/null || true
pkill -KILL -f "VLLM::[A-Z]" 2>/dev/null || true
for i in $(seq 1 60); do
  used=$(hy-smi --showmeminfo vram | awk "/Used Memory/{s+=\$NF} END{print s}")
  [ "$used" -lt 1500 ] && break
  sleep 2
done
echo "vram_after_stop=$used"
for i in $(seq 1 40); do curl -s -o /dev/null http://127.0.0.1:8117/health || break; sleep 1; done
pkill -KILL -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
sleep 2
rm -f $Q/runs/server.pid
cp $SP/vllm/models/qwen4_exp/amd/ops/moe_modular.py $SP/vllm/models/qwen4_exp/amd/ops/moe_modular.py.q4bak.pre_m3log 2>/dev/null || true
cp $P/moe_modular.py $SP/vllm/models/qwen4_exp/amd/ops/moe_modular.py
cp $SP/vllm/models/qwen4_exp/amd/low_latency_gemm.py $SP/vllm/models/qwen4_exp/amd/low_latency_gemm.py.q4bak.prehist 2>/dev/null || true
cp $P/low_latency_gemm.py $SP/vllm/models/qwen4_exp/amd/low_latency_gemm.py
cp $S/q4_gdn_fast.py $S/q4_gdn_fast.py.q4bak.prehit 2>/dev/null || true
cp $P/q4_gdn_fast.py $S/q4_gdn_fast.py
ls -lh $SP/vllm/models/qwen4_exp/amd/ops/libq4moeb.so
rm -rf $Q/ledger_next; mkdir -p $Q/ledger_next
rm -f $Q/runs/q4_splitk_stats_*.json /tmp/q4_hc_trace_*.json
cd $R
export Q4_RUNS=$Q/runs Q4_PORT=8117 Q4_HIP_BUILD=$Q/hip_build_single100
export Q4_HC_DOWN=1 Q4_FUSED_B=1 Q4_MOE_B=1 Q4_GEMV_V5=1 Q4_HC_HIP_CANDIDATE=0
export Q4_LEDGER_PROF=1 Q4_LEDGER_DIR=$Q/ledger_next
export Q4_HC_TRACE=1
nohup ./start.sh > $Q/start_next_v1.out 2>&1 &
echo started $!
