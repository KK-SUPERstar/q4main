#!/bin/bash
set -eu
export Q4HOME=/root/private_data
export Q4_RUNS=/root/q4runs/runK
mkdir -p "$Q4_RUNS"
ROOT=/root/q4runs/src-attn
export Q4_PORT=8117
export Q4_STEP_LEDGER=1 Q4_LEDGER_RECORD=0
export Q4_ATTN_SPLIT=1
export Q4_H2D_SPAN=1 Q4_H2D_CACHE=1
export Q4_QSA_INPLACE_META=1
export Q4_SAMPLER_UPLOAD_ON_ADMISSION=1
export Q4_BLOCK_COUNTS_DIRTY_UPLOAD=1
# runtime NUMA internalized default ON (no env needed); no thread cap
export Q4_TRITON_CACHE_DIR=/root/q4runs/runI/single100.CO2rVRTZ/triton
export Q4_QSA_BOUND_TILES=0 Q4_QSA_SKIP_EMPTY_TILES=0
export Q4_GEMV_PREFILL_LIMIT=0
export Q4_MTP_GATHER_RESIDUAL=0 Q4_MTP_LOCAL_ARGMAX=0 Q4_DRAFT_TAIL=0
export Q4_TARGET_GREEDY=0 Q4_MTP_TOKENS=2
export Q4_QSA_SHORT_DIRECT=0 Q4_HC_DOWN=0 Q4_HC_NT=0 Q4_GDN_SPEC3=0 Q4_MOE_ABI2=0
export PYTHONDONTWRITEBYTECODE=1
echo callsite > "$Q4_RUNS/commit"
bash "$ROOT/tools/q4acc/serve_single100.sh" > "$Q4_RUNS/server.log" 2>&1 &
echo $! > "$Q4_RUNS/server.pid"
