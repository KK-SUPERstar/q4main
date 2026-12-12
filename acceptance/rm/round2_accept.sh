#!/usr/bin/env bash
# round2_accept.sh — 第二轮真机验收（安装态唯一性 → 启动 → 8 token → 稳态 decode → 证据）。
#
# 设计前提：真机不允许再出现"手改副本/仓库里没有的文件"。
# 因此顺序固定为：装 → 断言安装态==HEAD manifest → ABI/严格导入预检 → 启动 → 采样。
#
# 用法（在真机上）：
#   Q4_REPO=/public/home/ac9nhstknb/q4main \
#   Q4_PY=/root/localenv/venv310/bin/python \
#   Q4_MODEL=/root/localmodel/model_qwen4_exp \
#   Q4_DTK=/opt/dtk Q4_PORT=8100 \
#   bash /public/home/ac9nhstknb/q4main/acceptance/rm/round2_accept.sh
#
# 只读约束：不复制环境、不迁移权重、不修改无关代码；只安装 overlay + 采样。
set -uo pipefail

Q4_REPO="${Q4_REPO:-/public/home/ac9nhstknb/q4main}"
Q4_PY="${Q4_PY:?需要 Q4_PY（venv python）}"
Q4_MODEL="${Q4_MODEL:?需要 Q4_MODEL（权重路径）}"
Q4_PORT="${Q4_PORT:-8100}"
Q4_DTK="${Q4_DTK:-/opt/dtk}"
Q4_PY_SP="${Q4_PY_SP:-$(dirname "$Q4_PY")/../lib/python3.10/site-packages}"
TS="$(date +%Y%m%d_%H%M%S)"
EV="${Q4_EV:-$Q4_REPO/acceptance/reports/rm_round2_$TS}"
mkdir -p "$EV"
exec > >(tee "$EV/00_accept.log") 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "== stage0 环境 =="
{ hostname; date -Is; uname -a; echo "repo=$Q4_REPO"; echo "py=$Q4_PY"; echo "sp=$Q4_PY_SP";
  echo "model=$Q4_MODEL"; echo "dtk=$Q4_DTK"; } | tee "$EV/01_env.txt"
"$Q4_PY" -V 2>&1 | tee -a "$EV/01_env.txt"
(command -v hy-smi >/dev/null && hy-smi --showproductname) 2>&1 | head -5 | tee -a "$EV/01_env.txt"
ls -d "$Q4_MODEL" "$Q4_PY_SP" >/dev/null 2>&1 || { say "FATAL 路径不存在"; exit 10; }

say "== stage1 安装 overlay（15 py + 8 so，写 MANIFEST）=="
"$Q4_PY" "$Q4_REPO/tools/install_overlay.py" --repo "$Q4_REPO" --target "$Q4_PY_SP" \
  || { say "FATAL overlay 安装失败"; exit 11; }

say "== stage2 安装态唯一性（必须 == HEAD manifest）=="
"$Q4_PY" "$Q4_REPO/tools/audit/install_identity.py" --installed "$Q4_PY_SP" \
  --manifest "$Q4_REPO/release/install_manifest_head.json" | tee "$EV/02_identity.txt"
IDENT_RC=${PIPESTATUS[0]}
[ "$IDENT_RC" = "0" ] || { say "FATAL 安装态与仓库 HEAD 不一致（drift），拒绝启动"; exit 12; }

say "== stage3 ABI 预检 + 严格导入（不启动服务）=="
Q4_PY="$Q4_PY" Q4_PY_SP="$Q4_PY_SP" Q4_MODEL="$Q4_MODEL" Q4_DTK="$Q4_DTK" Q4_PORT="$Q4_PORT" \
  bash "$Q4_REPO/ops/launch/start_hygon.sh" --check | tee "$EV/03_startcheck.txt"
CHECK_RC=${PIPESTATUS[0]}
[ "$CHECK_RC" = "0" ] || { say "FATAL start --check 失败（ABI 或原生导入）rc=$CHECK_RC"; exit 13; }

say "== stage4 启动 serve（日志 $EV/09_serve.log）=="
Q4_PY="$Q4_PY" Q4_PY_SP="$Q4_PY_SP" Q4_MODEL="$Q4_MODEL" Q4_DTK="$Q4_DTK" Q4_PORT="$Q4_PORT" \
  nohup bash "$Q4_REPO/ops/launch/start_hygon.sh" >"$EV/09_serve.log" 2>&1 &
SERVE_PID=$!
echo "$SERVE_PID" > "$EV/serve.pid"
say "serve pid=$SERVE_PID，等待 /health（上限 1200s）"
UP=0
for i in $(seq 1 240); do
  if curl -sf "http://127.0.0.1:$Q4_PORT/health" >/dev/null 2>&1; then UP=1; say "health OK after ${i}0s"; break; fi
  kill -0 "$SERVE_PID" 2>/dev/null || { say "FATAL 进程已退出"; break; }
  sleep 5
done
if [ "$UP" != "1" ]; then
  say "FATAL 未起来；日志尾部："; tail -60 "$EV/09_serve.log"; exit 14
fi

say "== stage5 启动自检行（HC / Dispatcher / 回退原因）=="
grep -nE "Q4_HC_BOOT_CHECK|Q4_DISPATCHER_BOOT_CHECK|note_fail|Q4_MOE_(MONO|SHARED)|libq4" "$EV/09_serve.log" \
  | head -80 | tee "$EV/04_bootchecks.txt" || echo "(无匹配)" | tee -a "$EV/04_bootchecks.txt"

say "== stage6 8 token 推理 =="
REQ8='{"model":"qwen4","prompt":"北京是中国的","max_tokens":8,"temperature":0,"stream":false}'
S=$(date +%s.%N)
curl -s -o "$EV/05_resp8.json" -w '%{http_code} %{time_starttransfer} %{time_total}\n' \
  -H 'Content-Type: application/json' -d "$REQ8" "http://127.0.0.1:$Q4_PORT/v1/completions" \
  | tee "$EV/06_lat8.txt"
E=$(date +%s.%N)
echo "wall_seconds=$(echo "$E - $S" | bc)" | tee -a "$EV/06_lat8.txt"
head -c 1200 "$EV/05_resp8.json" | tee "$EV/05_resp8_head.txt"

say "== stage7 稳态 decode（max_tokens=128，两次，取第二次）=="
for n in 1 2; do
  REQ128='{"model":"qwen4","prompt":"用三句话说明中国高铁的发展。","max_tokens":128,"temperature":0,"stream":false,"ignore_eos":true}'
  curl -s -o "$EV/07_steady_$n.json" -w "run$n http=%{http_code} ttfb=%{time_starttransfer} total=%{time_total}\n" \
    -H 'Content-Type: application/json' -d "$REQ128" "http://127.0.0.1:$Q4_PORT/v1/completions" \
    | tee -a "$EV/07_steady.txt"
done
"$Q4_PY" - "$EV" <<'PY' | tee -a "$EV/07_steady.txt"
import json, sys, glob, os
ev = sys.argv[1]
for p in sorted(glob.glob(os.path.join(ev, "07_steady_*.json"))):
    d = json.load(open(p))
    u = d.get("usage") or {}
    print(os.path.basename(p), "completion_tokens=", u.get("completion_tokens"),
          "prompt_tokens=", u.get("prompt_tokens"), "text_head=", (d["choices"][0].get("text") or "")[:40].replace("\n", " "))
PY

say "== stage8 运行态动态库（是否真加载自研 .so）=="
grep -c "" "$EV/serve.pid" >/dev/null
MAPS_TARGET=$(pgrep -f "vllm serve" | head -1 || true)
if [ -n "${MAPS_TARGET:-}" ]; then
  cat "/proc/$MAPS_TARGET/maps" | grep -o "/[^ ]*libq4[^ ]*\.so" | sort -u | tee "$EV/08_maps_libq4.txt"
  echo "--- 全部 .so 计数 ---" | tee -a "$EV/08_maps_libq4.txt"
  cat "/proc/$MAPS_TARGET/maps" | grep -c "\.so" | tee -a "$EV/08_maps_libq4.txt"
fi

say "== stage9 收尾：保留证据、停止进程 =="
kill "$SERVE_PID" 2>/dev/null || true
sleep 3
pgrep -f "vllm serve" | xargs -r kill 2>/dev/null || true
sleep 2
pgrep -f "vllm serve" >/dev/null && say "WARN 仍有 serve 进程残留" || say "serve 已停止"
say "证据目录：$EV"
ls -l "$EV" | tee "$EV/10_files.txt"
