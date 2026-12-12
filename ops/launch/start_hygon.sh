#!/usr/bin/env bash
# start_hygon.sh — 生产启动脚本（E11 转化）：所有引擎参数由求解结果派生，禁止手填。
# 用法：bash ops/launch/start_hygon.sh [--dry-run]
# 依赖：Q4_PY（venv python）、Q4_MODEL（权重路径）、Q4_PORT、Q4_PROD_CONFIG
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
Q4_PY="${Q4_PY:-}"
Q4_MODEL="${Q4_MODEL:-/public/home/ac9nhstknb/qwen4_vllm/model_qwen4_exp}"
Q4_PORT="${Q4_PORT:-8100}"
Q4_PY_SP="${Q4_PY_SP:-$(dirname "$Q4_PY")/../lib/python3.10/site-packages}"
Q4_PROD_CONFIG="${Q4_PROD_CONFIG:-$REPO_DIR/release/prod_config/qwen4_bw_bf16_tp2.json}"
DRY="${1:-}"

# 由求解结果派生参数（唯一事实来源：prod_config.json）
if ! DERIVED="$("$Q4_PY" -c "
import sys
sys.path.insert(0, '$REPO_DIR/release/prod_config')
import prod_config
cfg = prod_config.load_prod_config('$Q4_PROD_CONFIG'.rsplit('/', 1)[-1].removesuffix('.json'),
                                    base='$Q4_PROD_CONFIG')
print(' '.join(prod_config.derive_launch_args(cfg)))
print(' '.join(f'{k}={v}' for k, v in prod_config.graph_gate_env(cfg).items()))
")"; then
  echo "start_hygon: prod_config 派生参数失败（禁止手填参数绕过）" >&2
  exit 1
fi
ARGS="$(printf '%s\n' "$DERIVED" | sed -n '1p')"
GRAPH_ENV="$(printf '%s\n' "$DERIVED" | sed -n '2p')"
# R03 Graph 门控环境变量（默认 OFF；gate 在 vllm_fl/platform 上游包）
[ -n "$GRAPH_ENV" ] && export $GRAPH_ENV

# 入口必须与安装态一致：该 venv 的 vllm 包没有 __main__.py，且有 bin/vllm 的
# shebang 指向构建机 /root/private_data（不可用），故统一走 CLI 模块入口。
VLLM_ENTRY="${Q4_VLLM_ENTRY:-vllm.entrypoints.cli.main}"
CMD=("$Q4_PY" -m "$VLLM_ENTRY" serve "$Q4_MODEL" --trust-remote-code \
     --served-model-name qwen4 --port "$Q4_PORT" $ARGS \
     --engram-config '{"cpu_offload": false}')

if [ "$DRY" = "--dry-run" ]; then
  printf '%s\n' "${CMD[@]}"
  exit 0
fi
Q4_CHECK_ONLY=0
[ "$DRY" = "--check" ] && Q4_CHECK_ONLY=1

# ---- ABI 前置（ABI_FREEZE 冻结件；禁止用 SONAME 软链伪造依赖）----
# glog.so.1：libs/glog1/lib64（真实构建，soname=libglog.so.1）
# libstdc++：libs/gcc13（GLIBCXX_3.4.32）
# msgpack：libs/msgpack（DTK librocblas 的 DT_NEEDED，集群侧未随 DTK 提供时启用）
Q4_ABI_DIRS="$REPO_DIR/libs/glog1/lib64:$REPO_DIR/libs/gcc13:$REPO_DIR/libs/msgpack/lib"
Q4_TORCH_DIRS="$Q4_PY_SP/torch/lib:$Q4_PY_SP/torch.libs"

# DTK 库目录（等价 /opt/dtk/env.sh）：缺 libomp/rocm_smi/hip* 时 _C 无法解析
Q4_DTK="${Q4_DTK:-}"
if [ -z "$Q4_DTK" ]; then
  for c in /opt/dtk /public/software/compiler/dtk-26.04; do
    [ -d "$c" ] && Q4_DTK="$c" && break
  done
fi
Q4_DTK_DIRS=""
if [ -n "$Q4_DTK" ]; then
  for sub in .hyhal/rocm_smi/lib lib lib64 .hyhal/lib .hyhal/lib64 hip/lib dcc/lib llvm/lib opencl/lib dushmem/lib hsa/lib; do
    [ -d "$Q4_DTK/$sub" ] && Q4_DTK_DIRS="$Q4_DTK_DIRS:$Q4_DTK/$sub"
  done
  Q4_DTK_DIRS="${Q4_DTK_DIRS#:}"
fi
export LD_LIBRARY_PATH="$Q4_ABI_DIRS:$Q4_TORCH_DIRS${Q4_DTK_DIRS:+:$Q4_DTK_DIRS}:$LD_LIBRARY_PATH"

# 启动前强制 ABI 预检：任何 not found / 缺失安装态库都直接中止（正式验收禁止静默回退）
"$Q4_PY" "$REPO_DIR/tools/audit/abi_preflight.py" --repo "$REPO_DIR" --installed "$Q4_PY_SP" || {
  echo "start_hygon: ABI 预检失败，拒绝启动（见上表）" >&2
  exit 3
}

# 严格导入（正式验收模式）：vllm_fl 上游 __init__ 会用 debug 级吞掉 _C 加载失败，
# 这里显式导入一次，失败即拒绝启动——不允许"看起来启动了但原生扩展没加载"。
"$Q4_PY" - <<'PY' || { echo "start_hygon: 原生扩展严格导入失败，拒绝启动" >&2; exit 4; }
import importlib, os, sys
bad = []
for m in ("torch", "vllm", "vllm_fl", "vllm_fl._C", os.environ.get("Q4_VLLM_ENTRY", "vllm.entrypoints.cli.main")):
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append("%s: %s: %s" % (m, type(e).__name__, str(e)[:160]))
if bad:
    print("\n".join(bad)); sys.exit(1)
print("STRICT_IMPORT_OK")
PY

if [ "$Q4_CHECK_ONLY" = "1" ]; then
  echo "START_CHECK_OK（ABI 预检 + 严格导入通过；未启动服务）"
  exit 0
fi

export VLLM_WORKER_MULTIPROC_METHOD=spawn
exec "${CMD[@]}"
