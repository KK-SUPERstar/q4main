#!/usr/bin/env bash
set -uo pipefail
PORT="${PORT:-8101}"
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:${PORT}/health" || true)
if [ "$code" != "200" ]; then echo "[stop] port ${PORT} not serving (${code:-000})"; exit 0; fi
PIDS=$(ss -lntp 2>/dev/null | awk -v p=":${PORT}" '$4 ~ p {print $NF}' | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u | tr '\n' ' ')
[ -z "$PIDS" ] && PIDS=$(pgrep -f "vllm.*--port ${PORT}" | tr '\n' ' ')
echo "[stop] pids=$PIDS"
[ -z "$PIDS" ] && { echo "[stop] pid not found"; exit 1; }
kill -TERM $PIDS 2>/dev/null || true
for i in $(seq 1 30); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:${PORT}/health" || true)
  [ "$code" != "200" ] && { echo "[stop] stopped after ${i}s"; exit 0; }
  sleep 1
done
echo "[stop] TERM timeout, SIGKILL"; kill -KILL $PIDS 2>/dev/null || true
