#!/bin/bash
set -eu
ulimit -c 0
# R11（并发接线，2026-12-15）：
#   R10 已经把单流做到 48.4；单流余量见底，唯一到 100 的口径是聚合（M>1）。
#   本脚本只做一件事：把 max-num-seqs 参数化，并把 CUDA graph 捕获尺寸扩到
#   能覆盖 S*(1+k) 的验证批，使 M>1 不落在未捕获尺寸上。
#   S=1 时行为与 R10 完全一致（默认值可回归对比）。
#
#   Q4_MAX_SEQS   并发上限（默认 2）
#   Q4_MTP_TOKENS MTP k（0..3，默认 2）
#   Q4_ASYNC_SCHED 1=async 调度（默认 1）
#   Q4_GRAPH_ALL  1=捕获 1..S*(1+k) 全尺寸（默认 1，避免 padding 浪费）
export VLLM_COMPUTE_NANS_IN_LOGITS="${VLLM_COMPUTE_NANS_IN_LOGITS:-0}"
export Q4_QSA_DECODE_TOPK="${Q4_QSA_DECODE_TOPK:-1}"
export Q4_GDN_SIGMOID_NORM="${Q4_GDN_SIGMOID_NORM:-1}"
export Q4_GEMV_SPLITK="${Q4_GEMV_SPLITK:-1}"
# M>16 也走 split-K（分块），避免 decode 静默回退标准 GEMM
export Q4_GEMV_SPLITK_PREFILL="${Q4_GEMV_SPLITK_PREFILL:-1}"
export VLLM_GDN_DECODE_KERNEL=triton

k="${Q4_MTP_TOKENS:-2}"
case "$k" in 0|1|2|3) ;; *) printf 'Q4_MTP_TOKENS must be 0..3\n' >&2; exit 2 ;; esac
s="${Q4_MAX_SEQS:-2}"
case "$s" in 1|2|3|4|5|6|7|8) ;; *) printf 'Q4_MAX_SEQS must be 1..8\n' >&2; exit 2 ;; esac

q4_mtp_args=()
if [[ "$k" != "0" ]]; then
  q4_mtp_args=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$k}")
fi

top=$(( s * (k + 1) ))
[[ "$top" -lt 2 ]] && top=2
if [[ "${Q4_GRAPH_ALL:-1}" == "1" ]]; then
  sizes="1"
  for ((i=2; i<=top; i++)); do sizes="$sizes,$i"; done
else
  # 稀疏档位：只捕获 S 与 S*(k+1)，中间尺寸 pad 到最近档
  sizes="1,$s"
  [[ "$top" != "$s" ]] && sizes="$sizes,$top"
fi

q4_async_args=()
if [[ "${Q4_ASYNC_SCHED:-1}" == "1" ]]; then
  q4_async_args=(--async-scheduling)
fi

cd /root/private_data/qwen4_vllm
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_FL_HYGON_GRAPH=1
export Q4_RUNTIME_CTRL="${Q4_RUNTIME_CTRL:-/root/private_data/q4tmp/q4ctl.state}"
Q4_RUNTIME_SNAPSHOT_JSON='{}'
if [[ -f "$Q4_RUNTIME_CTRL" ]]; then
  Q4_RUNTIME_SNAPSHOT_JSON=$(<"$Q4_RUNTIME_CTRL")
fi
export Q4_RUNTIME_SNAPSHOT_JSON
printf 'R11 config: MTP k=%s MAX_SEQS=%s capture=[%s] NANS=%s ASYNC=%s\n' \
  "$k" "$s" "$sizes" "$VLLM_COMPUTE_NANS_IN_LOGITS" "${Q4_ASYNC_SCHED:-1}"
exec venv310/bin/python venv310/bin/vllm serve model_qwen4_exp --trust-remote-code --served-model-name qwen4 --port 8101 --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization "${Q4_GPU_MEM_UTIL:-0.93}" --max-num-seqs "$s" --engram-config '{"cpu_offload": false}' --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[$sizes]}" "${q4_mtp_args[@]}" "${q4_async_args[@]}"