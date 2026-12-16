#!/bin/bash
set -eu
ulimit -c 0
# R10（r8 一次性改造，2026-12-14）：
# ③ VLLM_COMPUTE_NANS_IN_LOGITS 默认 0：同步调度下 _get_nans_in_logits 每步
#    读回 host（gpu_model_runner:5415），是 TP0 图外 host 间隙的实锤来源之一。
#    env 设 1 可消融恢复。
export VLLM_COMPUTE_NANS_IN_LOGITS="${VLLM_COMPUTE_NANS_IN_LOGITS:-0}"
export Q4_QSA_DECODE_TOPK="${Q4_QSA_DECODE_TOPK:-1}"
export Q4_GDN_SIGMOID_NORM="${Q4_GDN_SIGMOID_NORM:-1}"
export Q4_GEMV_SPLITK="${Q4_GEMV_SPLITK:-1}"
export Q4_GEMV_SPLITK_PREFILL="${Q4_GEMV_SPLITK_PREFILL:-1}"
# Keep target arithmetic identical with and without MTP. The automatic CUDA
# fused GDN branch failed cross-mode token parity on this gfx936 deployment.
export VLLM_GDN_DECODE_KERNEL=triton
# ⑤ MTP k∈{0,1,2,3}，默认 2。mtp.py 已内建多步（spec_step_idx % num_mtp_layers、
#    set_skip_topk step0 选后续步复用、compact_topk_indices）；PLE/GDN state shape
#    已含 num_spec。原脚本硬限 0/1 是唯一阻塞。
k="${Q4_MTP_TOKENS:-2}"
case "$k" in
  0|1|2|3) ;;
  *) printf 'Q4_MTP_TOKENS must be 0..3\n' >&2; exit 2 ;;
esac
q4_mtp_args=()
if [[ "$k" != "0" ]]; then
  q4_mtp_args=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$k}")
fi
# capture sizes [1..1+k]：验证步 M=1+k；draft 步 M=1；k=0 → [1]
sizes="1"
for ((i=2; i<=k+1; i++)); do sizes="$sizes,$i"; done
# ③ async scheduling：与 MTP 兼容（config/vllm.py 显式允许 EAGLE/MTP；
#    runner:679 use_async_spec_decode 组合路径）。Q4_ASYNC_SCHED=0 消融回同步。
q4_async_args=()
if [[ "${Q4_ASYNC_SCHED:-1}" == "1" ]]; then
  q4_async_args=(--async-scheduling)
fi
# Until mixed prefill/decode parity is repaired, admit one request at a time.
cd /root/private_data/qwen4_vllm
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_FL_HYGON_GRAPH=1
export Q4_RUNTIME_CTRL="${Q4_RUNTIME_CTRL:-/root/private_data/q4tmp/q4ctl.state}"
Q4_RUNTIME_SNAPSHOT_JSON='{}'
if [[ -f "$Q4_RUNTIME_CTRL" ]]; then
  Q4_RUNTIME_SNAPSHOT_JSON=$(<"$Q4_RUNTIME_CTRL")
fi
export Q4_RUNTIME_SNAPSHOT_JSON
q4_snapshot_fingerprint=$(printf '%s' "$Q4_RUNTIME_SNAPSHOT_JSON" | sha256sum)
printf 'Q4 runtime snapshot SHA256 %s\n' "${q4_snapshot_fingerprint%% *}"
printf 'R10 config: MTP k=%s capture=[%s] NANS=%s ASYNC=%s\n' "$k" "$sizes" "$VLLM_COMPUTE_NANS_IN_LOGITS" "${Q4_ASYNC_SCHED:-1}"
# k=2 使 PLE/GDN state 槽（含 num_spec）增大，挤占 KV 余量（0.24<0.30 GiB 启动失败）；
# 0.92→0.93 补回 ~0.69 GB/卡，max-model-len 保持 8192。env 可消融。
exec venv310/bin/python venv310/bin/vllm serve model_qwen4_exp --trust-remote-code --served-model-name qwen4 --port 8101 --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization "${Q4_GPU_MEM_UTIL:-0.93}" --max-num-seqs 1 --engram-config '{"cpu_offload": false}' --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[$sizes]}" "${q4_mtp_args[@]}" "${q4_async_args[@]}"