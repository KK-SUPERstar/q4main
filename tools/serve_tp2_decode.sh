#!/bin/bash
set -eu
ulimit -c 0
export VLLM_COMPUTE_NANS_IN_LOGITS=1
export Q4_QSA_DECODE_TOPK="${Q4_QSA_DECODE_TOPK:-1}"
export Q4_GDN_SIGMOID_NORM="${Q4_GDN_SIGMOID_NORM:-1}"
export Q4_GEMV_SPLITK="${Q4_GEMV_SPLITK:-1}"
export Q4_GEMV_SPLITK_PREFILL="${Q4_GEMV_SPLITK_PREFILL:-1}"
# Keep target arithmetic identical with and without MTP. The automatic CUDA
# fused GDN branch failed cross-mode token parity on this gfx936 deployment.
export VLLM_GDN_DECODE_KERNEL=triton
# Until mixed prefill/decode parity is repaired, admit one request at a time.
# Other API requests queue. MTP still verifies multiple tokens for that request.
q4_mtp_args=()
case "${Q4_MTP_TOKENS:-1}" in
  0) ;;
  1) q4_mtp_args=(--speculative-config '{"method":"mtp","num_speculative_tokens":1}') ;;
  *) printf 'Q4_MTP_TOKENS must be 0 or 1\n' >&2; exit 2 ;;
esac
cd /root/private_data/qwen4_vllm
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_FL_HYGON_GRAPH=1
export Q4_RUNTIME_CTRL="${Q4_RUNTIME_CTRL:-/root/private_data/q4tmp/q4ctl.state}"
Q4_RUNTIME_SNAPSHOT_JSON='{}'
if [[ -f "$Q4_RUNTIME_CTRL" ]]; then
  Q4_RUNTIME_SNAPSHOT_JSON=$(<"$Q4_RUNTIME_CTRL")
fi
export Q4_RUNTIME_SNAPSHOT_JSON
# Both ranks inherit the same captured settings and never reread the live file.
q4_snapshot_fingerprint=$(printf '%s' "$Q4_RUNTIME_SNAPSHOT_JSON" | sha256sum)
printf 'Q4 runtime snapshot SHA256 %s\n' "${q4_snapshot_fingerprint%% *}"

exec venv310/bin/python venv310/bin/vllm serve model_qwen4_exp --trust-remote-code --served-model-name qwen4 --port 8101 --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.92 --max-num-seqs 1 --engram-config '{"cpu_offload": false}' --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2]}' "${q4_mtp_args[@]}"
