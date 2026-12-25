#!/bin/bash
# Sequential ablation on isolated exp_v9 bundle. Never touches production tree.
set -u
E=/public/home/libaibai2/q4ablation/exp_v9
EV=/public/home/libaibai2/q4ablation/evidence
mkdir -p "$EV"
LOG="$EV/ablate_v9.log"
run_one() {
  local name="$1"; shift
  echo "=== $(date) START $name ===" >> "$LOG"
  cd "$E" || exit 1
  Q4_PORT=8119 ./stop.sh >/dev/null 2>&1 || true
  sleep 6
  (
    source /tmp/q4env.sh
    unset Q4_MONO_MODE Q4_MONO_SEGMENTS Q4_LEDGER_DIR Q4_RUNTIME_CTRL Q4_RUNTIME_SNAPSHOT_JSON Q4_HC_DOWN_MODULAR Q4_LEDGER_PROF Q4_FUSED_B Q4_MOE_B Q4_GEMV_V5 Q4_HC_HIP_CANDIDATE Q4_HC_DOWN Q4_HIP_BUILD Q4_PINS_EXTRA
    export Q4_HC_DOWN=1 Q4_FUSED_B=1 Q4_MOE_B=1 Q4_GEMV_V5=1 Q4_HC_HIP_CANDIDATE=0 Q4_HIP_BUILD=/public/home/libaibai2/q4prep/hip_build_single100 Q4_RUNS=$E/runs Q4_PORT=8119
    for kv in "$@"; do export "$kv"; done
    cd "$E" || exit 1
    nohup ./start.sh >/tmp/start_${name}.log 2>&1 < /dev/null &
  )
  local ok=0
  for i in $(seq 1 90); do
    sleep 10
    code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8119/health || true)
    if [ "$code" = "200" ]; then ok=1; break; fi
    if ! pgrep -f "api_server.*--port 8119" >/dev/null 2>&1; then echo "service died" >> "$LOG"; break; fi
  done
  if [ "$ok" = "1" ]; then
    cd "$E"
    Q4_PORT=8119 timeout 120 ./bench.sh --verify "$name" 256 > "$EV/${name}.out" 2>&1
    cat "$EV/${name}.out" >> "$LOG"
    jf=$(find "$E/results" "$E/runs" -name "${name}*.json" 2>/dev/null | head -1)
    [ -n "$jf" ] && cp "$jf" "$EV/" || true
  else
    echo "=== $(date) FAILED TO START $name ===" >> "$LOG"
    tail -30 "$E/runs/server.log" >> "$LOG"
  fi
  echo "=== $(date) END $name ===" >> "$LOG"
  cd "$E" && Q4_PORT=8119 ./stop.sh >/dev/null 2>&1 || true
  sleep 5
}
run_one off_hc_down Q4_HC_DOWN=0
run_one off_fused_b Q4_FUSED_B=0
run_one off_moe_b Q4_MOE_B=0
run_one off_gemv_v5 Q4_GEMV_V5=0
echo "ALL_DONE $(date)" >> "$LOG"