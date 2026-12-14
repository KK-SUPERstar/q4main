#!/bin/bash
# R12 dispatch 取证专用启动：与生产配置一致 + split-K stats 落盘。
# 由 hipprof 包住启动。
set -eu
ulimit -c 0
cd /root/private_data/qwen4_vllm
export VLLM_COMPUTE_NANS_IN_LOGITS=0
export Q4_QSA_DECODE_TOPK=1
export Q4_GDN_SIGMOID_NORM=1
export Q4_GEMV_SPLITK=1
export Q4_GEMV_SPLITK_PREFILL=1
export Q4_GEMV_STATS_FILE=/root/private_data/q4tmp/splitk_stats.json
export VLLM_GDN_DECODE_KERNEL=triton
export Q4_MTP_TOKENS=2
export Q4_ASYNC_SCHED=1
rm -f /root/private_data/q4tmp/splitk_stats.json
exec venv310/bin/python venv310/bin/vllm serve model_qwen4_exp --trust-remote-code \
  --served-model-name qwen4 --port 8101 --tensor-parallel-size 2 --dtype bfloat16 \
  --max-model-len 8192 --gpu-memory-utilization 0.93 --max-num-seqs 4 \
  --engram-config '{"cpu_offload": false}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,5,6,7,8,9,10,11,12]}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --async-scheduling
