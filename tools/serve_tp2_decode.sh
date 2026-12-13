#!/bin/bash
set -eu
ulimit -c 0
export VLLM_COMPUTE_NANS_IN_LOGITS=1
export Q4_QSA_DECODE_TOPK="${Q4_QSA_DECODE_TOPK:-1}"
export Q4_GDN_SIGMOID_NORM="${Q4_GDN_SIGMOID_NORM:-1}"
cd /root/private_data/qwen4_vllm
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_FL_HYGON_GRAPH=1 Q4_RUNTIME_CTRL=/root/private_data/q4tmp/q4ctl.state
exec venv310/bin/python venv310/bin/vllm serve model_qwen4_exp --trust-remote-code --served-model-name qwen4 --port 8101 --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.92 --max-num-seqs 64 --engram-config '{"cpu_offload": false}' --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32,64]}'
