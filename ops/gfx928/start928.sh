#!/bin/bash
cd /root/private_data/qwen4_vllm || exit 1
. config/env.sh
export VLLM_HYGON_EXPERT_RESIDENCY=0
export VLLM_HYGON_NGRAM_CPU=0
exec venv310/bin/vllm serve /root/private_data/qwen4_vllm/model_qwen4_exp \
  --host 0.0.0.0 --port 8001 --trust-remote-code --served-model-name qwen4 \
  --tensor-parallel-size 2 --dtype float16 --max-model-len 4096 \
  --gpu-memory-utilization 0.95 --enforce-eager \
  --chat-template /root/private_data/qwen4_vllm/chat_template_official.jinja \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --engram-config '{"cpu_offload": false}'
