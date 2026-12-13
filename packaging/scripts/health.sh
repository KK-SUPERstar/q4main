#!/usr/bin/env bash
set -uo pipefail
PORT="${PORT:-8101}"
h=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:${PORT}/health" || true)
m=$(curl -s --max-time 5 "http://127.0.0.1:${PORT}/v1/models" | head -c 300 || true)
echo "[health] port=${PORT} /health=${h}"
echo "[health] /v1/models=${m}"
[ "$h" = "200" ] && echo "[health] OK" || { echo "[health] FAIL"; exit 1; }
