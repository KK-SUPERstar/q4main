#!/bin/bash
# Invoke in the gfx936 notebook. Starts one candidate and one measured suite.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
result_dir=${1:?pass a new result directory}
mkdir "$result_dir"
result_dir=$(cd "$result_dir" && pwd)
export Q4HOME=${Q4HOME:-/root/private_data}
export Q4_PORT=${Q4_PORT:-8117}
# NUMERICAL-GATE RESET 2026-12-18: self-built GEMM/conv/scan kernels changed
# accumulation order vs production hipBLAS/Triton and flipped greedy tokens.
# Measured same-device vs F.linear: HC Down split-K 1.8e-4 (1-3 ulp), HC Up
# 6e-5. GDN spec3 is a different recurrence than 07's Triton GDN. All reverted
# to the frozen-07 numeric surface; QSA warps/bound/skip and MTP soft opts reset.
export Q4_RUNS="$result_dir"
export Q4_STEP_LEDGER=1 Q4_LEDGER_RECORD=0
export Q4_MOE_CAPTURE_STATS=1
export Q4_QSA_BOUND_TILES=0 Q4_QSA_SKIP_EMPTY_TILES=0
# Uncapped split-K prefill keeps the token stream identical to frozen 07;
# a 16-row cap routes long prefill through the framework GEMM.
export Q4_GEMV_PREFILL_LIMIT=0
export Q4_MTP_GATHER_RESIDUAL=0 Q4_MTP_LOCAL_ARGMAX=0 Q4_DRAFT_TAIL=0
export Q4_TARGET_GREEDY=0 Q4_MTP_TOKENS=2
# ABI-2 MoE measured 49.6 tok/s median against 53.6 for the installed
# library and left the reference at token 3, so it stays off.
# Chronological short-QSA bypass stays off in the strict reference run until
# its index order has a numerical A/B; Q4_QSA_SHORT_MAXLEN bounds prompt+output.
export Q4_QSA_SHORT_DIRECT=0
export Q4_HC_DOWN=0 Q4_HC_NT=0 Q4_GDN_SPEC3=0 Q4_MOE_ABI2=0
git -C "$root" rev-parse HEAD > "$result_dir/commit"
if curl -fsS --max-time 2 "http://127.0.0.1:$Q4_PORT/health" >/dev/null; then
    echo "Candidate port is in use" >&2
    exit 2
fi
bash "$root/tools/q4acc/serve_single100.sh" > "$result_dir/server.log" 2>&1 &
server=$!
echo "$server" > "$result_dir/server.pid"
for ((i=0;i<120;i++)); do
    run=$(sed -n 's/^Run directory //p' "$result_dir/server.log" | head -1)
    if [[ -n "$run" && -d "$run/ledger" ]]; then break; fi
    kill -0 "$server"
    sleep 1
done
if [[ -z "${run:-}" || ! -d "$run/ledger" ]]; then exit 3; fi
python3 -B "$root/tools/q4acc/final_single100.py" --port "$Q4_PORT" \
    --reference "$Q4HOME/q4tmp/logs/bench_dist_07.json" \
    --warmup-ledger "$run/ledger" --result "$result_dir/result.json" \
    > "$result_dir/bench.log" 2>&1 &
bench=$!
trap 'kill "$bench" 2>/dev/null || true' EXIT
# Cancel a pending benchmark promptly if model startup fails.
while kill -0 "$bench" 2>/dev/null; do
    if ! kill -0 "$server" 2>/dev/null; then
        echo "Server stopped before completion" > "$result_dir/status"
        exit 4
    fi
    sleep 2
done
rc=0
wait "$bench" || rc=$?
echo "$rc" > "$result_dir/status"
trap - EXIT
exit "$rc"
