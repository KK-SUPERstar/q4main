#!/bin/bash
set -uo pipefail
B=/public/home/libaibai2/q4ablation/base1220
E=/public/home/libaibai2/q4ablation/exp_mono_prod
F=/workspace/q4mono/prod_mono_1225/frozen_exact_l2
DUMP=/workspace/q4mono/prod_mono_1225/live_dump
source /tmp/q4env.sh >/dev/null 2>&1 || true
echo "[eager] stopping base 8117 / exp 8118"
Q4_RUNS=$B/runs Q4_PORT=8117 $B/stop.sh > /tmp/stop_base8117.log 2>&1 || true
Q4_RUNS=$E/runs Q4_PORT=8118 $E/stop.sh > /tmp/stop_exp8118.log 2>&1 || true
sleep 3
unset Q4_MONO_MODE Q4_MONO_SEGMENTS Q4_MONO_SPLIT_LIB Q4_LEDGER_DIR Q4_LEDGER_PROF Q4_RUNTIME_CTRL Q4_RUNTIME_SNAPSHOT_JSON Q4_HC_DOWN_MODULAR Q4_HIP_BUILD Q4_FUSED_B Q4_MOE_B Q4_GEMV_V5 Q4_HC_HIP_CANDIDATE Q4_HC_DOWN Q4_PINS_EXTRA Q4_TRITON_CACHE_DIR Q4_RUNS Q4_PORT Q4_HOST Q4_MONO_DUMP_DIR Q4_MONO_DUMP_N
export Q4_TRITON_CACHE_DIR=/workspace/q4mono/eager_triton_cache
export Q4_PORT=8118 Q4_RUNS=$E/runs Q4_HOST=127.0.0.1 Q4HOME=$E/q4home Q4_TOKENIZER_DIR=$E/q4home/qwen4_vllm/tokenizer-compat Q4_CHAT_TEMPLATE=$E/q4home/qwen4_vllm/tokenizer-compat/chat_template.jinja Q4_ENABLE_CHAT=1
export Q4_MONO_MODE=hybrid Q4_MONO_SEGMENTS=moe Q4_MONO_SPLIT_LIB=$F/libq4layersplit_moex5.so Q4_MONO_HYBRID_MAX_M=4
export Q4_MONO_DUMP_DIR=$DUMP Q4_MONO_DUMP_N=4
(cd $F && sha256sum -c SHA256SUMS) || { echo "FROZEN_HASH_FAIL"; exit 30; }
rm -rf $E/runs; mkdir -p $E/runs $DUMP; rm -f $DUMP/ON $DUMP/*.pt $DUMP/dump_err.log
GEN=$E/runs/serve_generated.sh
Q4_SERVE_SRC=$E/app/tools/q4acc/serve_single100.sh \
Q4_SERVE_DST=$GEN \
Q4_APP_ROOT=$E/app \
Q4_HOST=127.0.0.1 \
Q4_TOKENIZER_DIR=$E/q4home/qwen4_vllm/tokenizer-compat \
Q4_CHAT_TEMPLATE=$E/q4home/qwen4_vllm/tokenizer-compat/chat_template.jinja \
Q4_ENABLE_CHAT=1 \
$E/q4home/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10 $E/scripts/patch_serve.py || { echo PATCH_FAIL; exit 31; }
python3 - "$GEN" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
key = 'exec "$Q4PY" -m vllm.entrypoints.openai.api_server \\\n'
assert key in s, 'exec line missing'
s = s.replace(key, key + '  --enforce-eager \\\n', 1)
open(p, 'w').write(s)
print('patched eager serve script')
PY
cd $E
setsid bash "$GEN" > "$E/runs/server.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$E/runs/server.pid"
echo "[eager] launched pid=$pid port=8118 log=$E/runs/server.log"