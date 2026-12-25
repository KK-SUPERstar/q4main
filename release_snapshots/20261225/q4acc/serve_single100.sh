#!/bin/bash
# Notebook adaptation of tools/serve_tp2_cluster.sh for the TP2 gfx936 Notebook.
set -eu
# Adapted from the untracked serve_tp2_notebook.sh (178b9573).
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export Q4HOME=${Q4HOME:-/root/private_data}
export Q4_PORT=${Q4_PORT:-8117}
[[ "$Q4_PORT" =~ ^[1-9][0-9]{0,4}$ && "$Q4_PORT" != 8101 && "$Q4_PORT" != 6666 && "$Q4_PORT" -le 65535 ]] || exit 2
[[ "${Q4_MAX_SEQS:-1}" == 1 ]] || exit 2
# shellcheck disable=SC1091
source "$ROOT/tools/activate_q4env.sh" >/dev/null
set -eu
RUNS=${Q4_RUNS:-$Q4HOME/q4-single100-runs}
mkdir -p "$RUNS"
RUN=$(mktemp -d "$RUNS/single100.XXXXXXXX")
export TMPDIR="$RUN/tmp" Q4_LEDGER_DIR="$RUN/ledger"
export TRITON_CACHE_DIR=${Q4_TRITON_CACHE_DIR:-$RUN/triton}
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"
if [[ "${Q4_LEDGER_LOCAL:-0}" == 1 && "${1:-}" != --stage-only ]]; then
  local_ledger=$(mktemp -d /tmp/q4-host-ledger.XXXXXXXX)
  ln -s "$local_ledger" "$RUN/ledger"
  export Q4_LEDGER_DIR="$local_ledger"
else
  mkdir -p "$Q4_LEDGER_DIR"
fi
export PYTHONDONTWRITEBYTECODE=1
export TRITON_HIP_CLANG_PATH=${TRITON_HIP_CLANG_PATH:-/opt/dtk/aillvm/bin/clang}
export TRITON_HIP_LLD_PATH=${TRITON_HIP_LLD_PATH:-/opt/dtk/aillvm/bin/ld.lld}
export Q4_LEDGER_RECORD=${Q4_LEDGER_RECORD:-${Q4_STEP_LEDGER:-0}}
export Q4_LEDGER_PROF=0
if [[ "${Q4_MOE_CAPTURE_STATS:-0}" == 1 ]]; then
  export Q4_MOE_MODULAR_STATS_FILE="$RUN/moe.json"
  export Q4_MOE_MODULAR_STATS_PER_PID=1
fi
export Q4_TARGET_GREEDY=${Q4_TARGET_GREEDY:-0}
export Q4_TOKEN_AUDIT=${Q4_TOKEN_AUDIT:-0}
export Q4_DRAFT_TAIL=${Q4_DRAFT_TAIL:-0}
export Q4_HC_DOWN=${Q4_HC_DOWN:-0}
export Q4_HC_NT=${Q4_HC_NT:-0}
export Q4_GDN_SPEC3=${Q4_GDN_SPEC3:-0}
export Q4_GEMV_PREFILL_LIMIT=${Q4_GEMV_PREFILL_LIMIT:-0}
if [[ "$Q4_GDN_SPEC3" == 1 || "$Q4_HC_NT" == 1 || "$Q4_HC_DOWN" == 1 ]]; then
  src="$ROOT/ops/gfx936/lib/q4_single100.hip"
  libdir=${Q4_HIP_BUILD:?Select an isolated HIP build}
  cp "$libdir/libq4single100.so" "$RUN/libq4single100.so"
  cp "$src" "$RUN/op.hip"
  cp "$ROOT/ops/gfx936/lib/q4_gemv_bf16_nt_splitk_fused.hip" "$RUN/"
  (cd "$RUN" && sha256sum -c "$libdir/SHA256SUMS")
  export Q4_SINGLE100_SO="$RUN/libq4single100.so"
fi
if [[ "$Q4_HC_NT" == 1 || "$Q4_HC_DOWN" == 1 ]]; then export Q4_HC_HIP_CANDIDATE=0; fi
if [[ "${Q4_MOE_ABI2:-0}" == 1 ]]; then
  libdir=${Q4_HIP_BUILD:?Select an isolated HIP build}
  cp "$libdir/libq4moe_bf16.so" "$RUN/"
  cp "$ROOT/ops/gfx936/lib/q4_moe_bf16_grouped_indirect.hip" "$RUN/moe.hip"
  (cd "$RUN" && sha256sum -c "$libdir/MOE_SHA256SUMS")
  export Q4_MOE_LIB="$RUN/libq4moe_bf16.so"
fi
echo "TARGET_GREEDY=$Q4_TARGET_GREEDY DRAFT_TAIL=$Q4_DRAFT_TAIL HC_NT=$Q4_HC_NT HC_DOWN=$Q4_HC_DOWN GDN_SPEC3=$Q4_GDN_SPEC3 AUDIT=$Q4_TOKEN_AUDIT PREFILL_LIMIT=$Q4_GEMV_PREFILL_LIMIT"
echo "Run directory $RUN"
"$Q4PY" -S "$ROOT/tools/q4acc/stage_single100.py" "$Q4SP" "$RUN/imports"
export PYTHONPATH="$RUN/imports:$ROOT/tools/cluster_shim:$PYTHONPATH"
export Q4_QSA_SHORT_DIRECT=${Q4_QSA_SHORT_DIRECT:-0}
export Q4_QSA_SKIP_EMPTY_TILES=${Q4_QSA_SKIP_EMPTY_TILES:-0}
export Q4_MTP_GATHER_RESIDUAL=${Q4_MTP_GATHER_RESIDUAL:-0}
export Q4_QSA_DECODE_WARPS=${Q4_QSA_DECODE_WARPS:-4}
case "$Q4_QSA_DECODE_WARPS" in 4|8) ;; *) exit 2 ;; esac
echo "QSA_WARPS=$Q4_QSA_DECODE_WARPS QSA_SKIP=$Q4_QSA_SKIP_EMPTY_TILES MTP_GATHER=$Q4_MTP_GATHER_RESIDUAL RECORD=$Q4_LEDGER_RECORD"
if [[ "${1:-}" == --stage-only ]]; then exit 0; fi
# ZeroMQ appends a UUID to TMPDIR. Linux allows 107 bytes for the
# entire Unix socket path. Keep IPC and compiler temporaries node-local.
short_tmp=$(mktemp -d /tmp/q4s.XXXXXXXX)
export TMPDIR="$short_tmp" VLLM_RPC_BASE_PATH="$short_tmp"
printf '%s\n' "$short_tmp" > "$RUN/runtime_tmp"
export VLLM_COMPUTE_NANS_IN_LOGITS="${VLLM_COMPUTE_NANS_IN_LOGITS:-0}"
export Q4_QSA_DECODE_TOPK="${Q4_QSA_DECODE_TOPK:-1}"
export Q4_GDN_SIGMOID_NORM="${Q4_GDN_SIGMOID_NORM:-1}"
export Q4_GEMV_SPLITK="${Q4_GEMV_SPLITK:-1}"
export Q4_GEMV_SPLITK_PREFILL="${Q4_GEMV_SPLITK_PREFILL:-1}"
export VLLM_GDN_DECODE_KERNEL=triton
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
  if [[ -n "${Q4_MTP_BATCH_SCHEDULE:-}" ]]; then
    schedule=$("$Q4PY" -S "$ROOT/tools/q4acc/single100_schedule.py" "$k" "$Q4_MTP_BATCH_SCHEDULE")
    spec_extra="$spec_extra,\"num_speculative_tokens_per_batch_size\":$schedule"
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
cd "$RUN"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_FL_HYGON_GRAPH=1
export Q4_RUNTIME_CTRL="${Q4_RUNTIME_CTRL:-$RUN/q4ctl.state}"
Q4_RUNTIME_SNAPSHOT_JSON='{}'
[[ -f "$Q4_RUNTIME_CTRL" ]] && Q4_RUNTIME_SNAPSHOT_JSON=$(<"$Q4_RUNTIME_CTRL")
export Q4_RUNTIME_SNAPSHOT_JSON
echo "NOTEBOOK config: MTP k=$k MAX_SEQS=$s capture=[$sizes] ASYNC=${Q4_ASYNC_SCHED:-1} QSA_INPLACE=${Q4_QSA_INPLACE_META} LOCAL_ARGMAX=${Q4_MTP_LOCAL_ARGMAX:-0} PY=$(basename "$Q4PY")"
exec "$Q4PY" -m vllm.entrypoints.openai.api_server \
  --host 127.0.0.1 --model "$Q4HOME/qwen4_vllm/model_qwen4_exp" --trust-remote-code --served-model-name qwen4 \
  --port "$Q4_PORT" --tensor-parallel-size 2 --dtype bfloat16 \
  --max-model-len "${Q4_MAX_LEN:-8192}" --gpu-memory-utilization "${Q4_GPU_MEM_UTIL:-0.93}" \
  --max-num-seqs "$s" --engram-config '{"cpu_offload": false}' \
  --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[$sizes]}" \
  "${q4_mtp_args[@]}" "${q4_async_args[@]}"
