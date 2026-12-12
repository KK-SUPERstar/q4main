#!/usr/bin/env bash
# start_hygon.sh — 生产启动脚本（E11 转化）：所有引擎参数由求解结果派生，禁止手填。
# 用法：bash ops/launch/start_hygon.sh [--dry-run]
# 依赖：Q4_PY（venv python）、Q4_MODEL（权重路径）、Q4_PORT、Q4_PROD_CONFIG
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
Q4_PY="${Q4_PY:-}"
Q4_MODEL="${Q4_MODEL:-/public/home/ac9nhstknb/qwen4_vllm/model_qwen4_exp}"
Q4_PORT="${Q4_PORT:-8100}"
Q4_PROD_CONFIG="${Q4_PROD_CONFIG:-$REPO_DIR/release/prod_config/qwen4_bw_bf16_tp2.json}"
DRY="${1:-}"

# 由求解结果派生参数（唯一事实来源：prod_config.json）
if ! ARGS="$("$Q4_PY" -c "
import sys
sys.path.insert(0, '$REPO_DIR/release/prod_config')
import prod_config
cfg = prod_config.load_prod_config('$Q4_PROD_CONFIG'.rsplit('/', 1)[-1].removesuffix('.json'),
                                    base='$Q4_PROD_CONFIG')
print(' '.join(prod_config.derive_launch_args(cfg)))
")"; then
  echo "start_hygon: prod_config 派生参数失败（禁止手填参数绕过）" >&2
  exit 1
fi

CMD=("$Q4_PY" -m vllm serve "$Q4_MODEL" --trust-remote-code \
     --served-model-name qwen4 --port "$Q4_PORT" $ARGS \
     --engram-config '{"cpu_offload": false}')

if [ "$DRY" = "--dry-run" ]; then
  printf '%s\n' "${CMD[@]}"
  exit 0
fi

source /opt/dtk/env.sh 2>/dev/null || true
export VLLM_WORKER_MULTIPROC_METHOD=spawn
exec "${CMD[@]}"
