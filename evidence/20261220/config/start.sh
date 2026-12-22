#!/bin/bash
# Q4 single-user TP2 launcher. Mount this bundle anywhere, point Q4_MODEL_DIR
# at the weights, run ./start.sh.
set -euo pipefail
BUNDLE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

export Q4HOME="${Q4HOME:-$BUNDLE/q4home}"
export Q4_PORT="${Q4_PORT:-8117}"
export Q4_HOST="${Q4_HOST:-0.0.0.0}"
export Q4_RUNS="${Q4_RUNS:-$BUNDLE/runs}"
if [ -z "${Q4_MODEL_DIR:-}" ]; then
  for _cand in \
    "$Q4HOME/qwen4_vllm/model_qwen4_exp" \
    "$BUNDLE/../qwen4_vllm/model_qwen4_exp" \
    "$BUNDLE/../model_qwen4_exp" \
    "/root/private_data/qwen4_vllm/model_qwen4_exp" \
    "/public/home/${USER:-}/qwen4_vllm/model_qwen4_exp" ; do
    if [ -f "$_cand/config.json" ]; then Q4_MODEL_DIR="$_cand"; break; fi
  done
fi
if [ -z "${Q4_MODEL_DIR:-}" ]; then
  for _cand in "$BUNDLE"/../*qwen4*/ "$BUNDLE"/../qwen4_vllm/*/ "$BUNDLE"/../*[Mm]odel*/ ; do
    if [ -f "${_cand}config.json" ]; then Q4_MODEL_DIR="${_cand%/}"; break; fi
  done
fi
if [ -z "${Q4_MODEL_DIR:-}" ]; then
  Q4_MODEL_DIR="$BUNDLE/../qwen4_vllm/model_qwen4_exp"
  echo "WARN: no model dir auto-detected, falling back to $Q4_MODEL_DIR" >&2
  echo "WARN: accepted: \$Q4_MODEL_DIR, <bundle>/q4home/qwen4_vllm/model_qwen4_exp, <bundle>/../qwen4_vllm/model_qwen4_exp, /root/private_data/qwen4_vllm/model_qwen4_exp, /public/home/\$USER/qwen4_vllm/model_qwen4_exp" >&2
fi
export Q4_MODEL_DIR
export Q4_ENABLE_CHAT="${Q4_ENABLE_CHAT:-1}"
export Q4_TOKENIZER_DIR="${Q4_TOKENIZER_DIR:-$Q4HOME/qwen4_vllm/tokenizer-compat}"
export Q4_CHAT_TEMPLATE="${Q4_CHAT_TEMPLATE:-$Q4_TOKENIZER_DIR/chat_template.jinja}"
export Q4_TRITON_CACHE_DIR="${Q4_TRITON_CACHE_DIR:-$BUNDLE/triton-cache}"

# production decode switches (runN-equivalent)
export Q4_STEP_LEDGER=1 Q4_LEDGER_RECORD=0
export Q4_ATTN_SPLIT=1
export Q4_H2D_SPAN=1 Q4_H2D_CACHE=1
export Q4_QSA_INPLACE_META=1
export Q4_SAMPLER_UPLOAD_ON_ADMISSION=1
export Q4_BLOCK_COUNTS_DIRTY_UPLOAD=1
export Q4_QSA_BOUND_TILES="${Q4_QSA_BOUND_TILES:-1}" Q4_QSA_SKIP_EMPTY_TILES="${Q4_QSA_SKIP_EMPTY_TILES:-1}" Q4_QSA_DECODE_WARPS="${Q4_QSA_DECODE_WARPS:-8}"
export Q4_GEMV_PREFILL_LIMIT="${Q4_GEMV_PREFILL_LIMIT:-0}"
export Q4_MTP_GATHER_RESIDUAL="${Q4_MTP_GATHER_RESIDUAL:-1}" Q4_MTP_LOCAL_ARGMAX="${Q4_MTP_LOCAL_ARGMAX:-1}" Q4_DRAFT_TAIL="${Q4_DRAFT_TAIL:-1}"
export Q4_TARGET_GREEDY="${Q4_TARGET_GREEDY:-0}" Q4_MTP_TOKENS=2
export Q4_QSA_SHORT_DIRECT="${Q4_QSA_SHORT_DIRECT:-0}" Q4_HC_DOWN="${Q4_HC_DOWN:-0}" Q4_HC_NT="${Q4_HC_NT:-0}" Q4_GDN_SPEC3="${Q4_GDN_SPEC3:-0}" Q4_MOE_ABI2=0
export Q4_MAX_SEQS="${Q4_MAX_SEQS:-1}" Q4_MAX_LEN="${Q4_MAX_LEN:-8192}" Q4_GPU_MEM_UTIL="${Q4_GPU_MEM_UTIL:-0.93}" Q4_ASYNC_SCHED="${Q4_ASYNC_SCHED:-1}"
export Q4_RUNTIME_NUMA="${Q4_RUNTIME_NUMA:-1}"
export Q4_GDN_EMPTY="${Q4_GDN_EMPTY:-1}"
export VLLM_FL_FLAGOS_BLACKLIST_APPEND="${VLLM_FL_FLAGOS_BLACKLIST_APPEND:-copy_,to_copy}"
export Q4_ATTN_FAST="${Q4_ATTN_FAST:-1}" Q4_ATTN_FAST_PLE="${Q4_ATTN_FAST_PLE:-1}"
export Q4_HOST_FAST="${Q4_HOST_FAST:-1}" Q4_EMB_FULL="${Q4_EMB_FULL:-1}" Q4_HEAD_FAST="${Q4_HEAD_FAST:-1}"
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "$Q4_RUNS" "$Q4_TRITON_CACHE_DIR"

if [ ! -d "$Q4_MODEL_DIR" ]; then
  echo "ERROR: model directory not found: $Q4_MODEL_DIR" >&2
  echo "Mount weights and retry: Q4_MODEL_DIR=/path/to/model_qwen4_exp $0" >&2
  exit 2
fi
if [ "$Q4_MODEL_DIR" != "$Q4HOME/qwen4_vllm/model_qwen4_exp" ]; then
  rm -f "$Q4HOME/qwen4_vllm/model_qwen4_exp"
  ln -s "$Q4_MODEL_DIR" "$Q4HOME/qwen4_vllm/model_qwen4_exp"
fi

if [ -f "$Q4_RUNS/server.pid" ]; then
  oldpid=$(cat "$Q4_RUNS/server.pid" || true)
  if [ -n "${oldpid:-}" ] && kill -0 "$oldpid" 2>/dev/null; then
    echo "Q4 already running pid=$oldpid port=$Q4_PORT"; exit 0
  fi
fi
if curl -sS -m 2 "http://127.0.0.1:$Q4_PORT/health" >/dev/null 2>&1; then
  echo "ERROR: port $Q4_PORT already serves /health, but no pid file in $Q4_RUNS" >&2
  exit 3
fi

GEN="$Q4_RUNS/serve_generated.sh"
Q4_SERVE_SRC="$BUNDLE/app/tools/q4acc/serve_single100.sh" \
Q4_SERVE_DST="$GEN" \
Q4_APP_ROOT="$BUNDLE/app" \
Q4_HOST="$Q4_HOST" Q4_TOKENIZER_DIR="$Q4_TOKENIZER_DIR" \
Q4_CHAT_TEMPLATE="$Q4_CHAT_TEMPLATE" Q4_ENABLE_CHAT="$Q4_ENABLE_CHAT" \
"$Q4HOME/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10" "$BUNDLE/scripts/patch_serve.py"

echo "$(date -Is) start port=$Q4_PORT host=$Q4_HOST model=$Q4_MODEL_DIR chat=$Q4_ENABLE_CHAT" > "$Q4_RUNS/commit"
setsid bash "$GEN" > "$Q4_RUNS/server.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$Q4_RUNS/server.pid"
echo "started pid=$pid"
echo "log:  $Q4_RUNS/server.log"
echo "wait: curl -sS http://127.0.0.1:$Q4_PORT/health"
