#!/usr/bin/env bash
# 唯一启动入口：转发到 tools/serve_tp2_decode.sh，禁止另写一套参数。
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
echo "[start] repo=$ROOT port=${PORT:-8101}"
exec bash "$ROOT/tools/serve_tp2_decode.sh"
