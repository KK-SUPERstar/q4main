#!/bin/bash
# R13 生产启动包装：启动服务 → 等 health=200 → 全覆盖 JIT 预热 → 校验通过后退出。
# 服务保持运行。预热只影响启动期，不改服务运行态。
# 用法：bash tools/launch_with_warmup.sh [extra env 同 serve_tp2_decode_r11.sh]
# 开关：Q4_WARMUP_LONG（默认 2048 长上下文预热 token 数），Q4_SKIP_WARMUP=1 跳过。
set -u

LOG="${Q4_LOG:-/root/private_data/q4tmp/serve_prod.log}"
LONG="${Q4_WARMUP_LONG:-2048}"

cd "$(dirname "$0")/.."
if [ "${Q4_SKIP_WARMUP:-0}" = "1" ]; then
  exec bash tools/serve_tp2_decode_r11.sh
fi

nohup setsid bash -c "exec bash tools/serve_tp2_decode_r11.sh" > "$LOG" 2>&1 < /dev/null &
echo "server launching, log=$LOG"

# 轮询 health，最多 30 分钟（全档位捕获编译较久）
ok=""
for i in $(seq 1 180); do
  code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8101/health 2>/dev/null || echo 000)
  if [ "$code" = "200" ]; then ok=1; break; fi
  sleep 10
done
if [ -z "$ok" ]; then
  echo "FATAL: health never reached 200; last log lines:" >&2
  tail -5 "$LOG" >&2
  exit 1
fi
echo "health=200 at $(date +%H:%M:%S), starting JIT warmup"

before=$(grep -ac "Triton kernel JIT" "$LOG" 2>/dev/null || echo 0)
/root/private_data/qwen4_vllm/venv310/bin/python tools/warmup_jit_r11.py --long-tokens "$LONG"
rc=$?
after=$(grep -ac "Triton kernel JIT" "$LOG" 2>/dev/null || echo 0)
echo "jit_warn: before=$before after=$after (expected: only the 1st warmup pass adds warnings)"
echo "warmup exit=$rc"
if [ $rc -ne 0 ]; then
  echo "FATAL: warmup failed; server still running, check TTFT spikes manually" >&2
  exit 1
fi
echo "warmup PASS; server is serving with all Triton shapes precompiled"