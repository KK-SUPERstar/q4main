#!/bin/bash
# R14 cluster launcher: same knobs as serve_tp2_decode_r11.sh, but
#  - paths on /public/home (cluster), $Q4PY instead of venv310/bin/python
#  - PYTHONPATH prefixed with q4main/tools/cluster_shim (llguidance needs GLIBC_2.30,
#    cluster nodes are 2.28; shim disables structured output only)
set -eu
source /public/home/ac9nhstknb/q4main/tools/activate_q4env.sh >/dev/null 2>&1
export PYTHONPATH=/public/home/ac9nhstknb/q4main/tools/cluster_shim:$PYTHONPATH
export VLLM_COMPUTE_NANS_IN_LOGITS="${VLLM_COMPUTE_NANS_IN_LOGITS:-0}"
export Q4_QSA_DECODE_TOPK="${Q4_QSA_DECODE_TOPK:-1}"
export Q4_GDN_SIGMOID_NORM="${Q4_GDN_SIGMOID_NORM:-1}"
export Q4_GEMV_SPLITK="${Q4_GEMV_SPLITK:-1}"
export Q4_GEMV_SPLITK_PREFILL="${Q4_GEMV_SPLITK_PREFILL:-1}"
export VLLM_GDN_DECODE_KERNEL=triton
# R15: draft decode 元数据原地刷新（默认 0，与 R14 行为一致）
export Q4_QSA_INPLACE_META="${Q4_QSA_INPLACE_META:-0}"
k="${Q4_MTP_TOKENS:-2}"
case "$k" in 0|1|2|3) ;; *) echo "Q4_MTP_TOKENS must be 0..3" >&2; exit 2 ;; esac
s="${Q4_MAX_SEQS:-1}"
case "$s" in 1|2|3|4|5|6|7|8) ;; *) echo "Q4_MAX_SEQS must be 1..8" >&2; exit 2 ;; esac
q4_mtp_args=()
if [[ "$k" != "0" ]]; then
  spec_extra=""
  if [[ "${Q4_MTP_LOCAL_ARGMAX:-0}" == "1" ]]; then
    spec_extra=',"use_local_argmax_reduction":true'
  fi
  q4_mtp_args=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$k$spec_extra}")
fi
top=$(( s * (k + 1) ))
[[ "$top" -lt 2 ]] && top=2
if [[ "${Q4_GRAPH_ALL:-1}" == "1" ]]; then
  sizes="1"; for ((i=2; i<=top; i++)); do sizes="$sizes,$i"; done
else
  sizes="1,$s"; [[ "$top" != "$s" ]] && sizes="$sizes,$top"
fi
q4_async_args=()
if [[ "${Q4_ASYNC_SCHED:-1}" == "1" ]]; then q4_async_args=(--async-scheduling); fi
cd /public/home/ac9nhstknb/qwen4_vllm
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_FL_HYGON_GRAPH=1
export Q4_RUNTIME_CTRL="${Q4_RUNTIME_CTRL:-/public/home/ac9nhstknb/q4tmp/q4ctl.state}"
Q4_RUNTIME_SNAPSHOT_JSON='{}'
[[ -f "$Q4_RUNTIME_CTRL" ]] && Q4_RUNTIME_SNAPSHOT_JSON=$(<"$Q4_RUNTIME_CTRL")
export Q4_RUNTIME_SNAPSHOT_JSON
echo "CLUSTER config: MTP k=$k MAX_SEQS=$s capture=[$sizes] ASYNC=${Q4_ASYNC_SCHED:-1} QSA_INPLACE=${Q4_QSA_INPLACE_META} LOCAL_ARGMAX=${Q4_MTP_LOCAL_ARGMAX:-0} PY=$(basename $Q4PY)"
exec "$Q4PY" -m vllm.entrypoints.openai.api_server \
  --model model_qwen4_exp --trust-remote-code --served-model-name qwen4 \
  --port "${Q4_PORT:-8101}" --tensor-parallel-size 2 --dtype bfloat16 \
  --max-model-len "${Q4_MAX_LEN:-8192}" --gpu-memory-utilization "${Q4_GPU_MEM_UTIL:-0.93}" \
  --max-num-seqs "$s" --engram-config '{"cpu_offload": false}' \
  --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[$sizes]}" \
  "${q4_mtp_args[@]}" "${q4_async_args[@]}"
