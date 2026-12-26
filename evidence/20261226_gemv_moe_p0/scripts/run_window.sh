#!/bin/bash
ulimit -c 0
E4=/root/q4-release/evidence/20261226_moe_gemv_p0
LOG=$E4/logs/window_master.log
exec >> "$LOG" 2>&1
echo "===== WINDOW START $(date -Is) ====="

RESTORED=0
restore_prod() {
  if [ "$RESTORED" = "1" ]; then return; fi
  RESTORED=1
  echo "----- RESTORE PROD $(date -Is) -----"
  bash /root/q4-release/stop.sh || true
  # wait for leftover kfd holders after benchmark
  for i in $(seq 1 30); do
    n=$(python3 - <<'PY'
import glob, os
pids=set()
for p in glob.glob('/proc/[0-9]*/fd/*'):
    try:
        t=os.readlink(p)
        if '/dev/kfd' in t or '/dev/dri/renderD' in t:
            pids.add(p.split('/')[2])
    except Exception:
        pass
print(len(pids))
PY
)
    [ "$n" = "0" ] && break
    sleep 1
  done
  cd /root/q4-release
  setsid nohup python3 /root/q4-release/evidence/20261226_full_model_layer_entry/tools/start_prod_from_snapshot.py > $E4/logs/prod_restore.out 2>&1 < /dev/null &
  echo "restore launched pid=$! at $(date -Is)"
}
trap restore_prod EXIT INT TERM


# Preflight existence checks BEFORE touching production
for f in   $E4/scripts/run_bench_child.py   $E4/scripts/bench_moe_gemv.py   $E4/build/libgemv_opt.so   $E4/build/libmoe_opt.so   $E4/build/libmoe_prof.so   $E4/build/libprobe.so   /root/q4-release/runs/single100.fzzm7P9a/imports/vllm/models/qwen4_exp/amd/lib/libq4gemv_nt_splitk_fused.so   /root/q4-release/app/libs/q4mono_l15/libq4layersplit_optl15_rebuild.so   /root/q4-release/evidence/20261226_full_model_layer_entry/tools/start_prod_from_snapshot.py; do
  if [ ! -r "$f" ]; then echo "PREFLIGHT FAIL missing $f"; exit 9; fi
done
echo "preflight all files present OK"

PID=$(cat /root/q4-release/runs/server.pid 2>/dev/null || true)
echo "current prod pid=$PID"
if [ -z "$PID" ] || ! kill -0 "$PID" 2>/dev/null; then
  echo "ERROR: prod pid not alive; aborting before stop"
  exit 2
fi
H=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8117/health || true)
echo "prod health before stop=$H"
if [ "$H" != "200" ]; then
  echo "ERROR: prod health=$H not 200 before planned window; aborting stop"
  exit 3
fi
mkdir -p $E4/env && chmod 700 $E4/env
cp /proc/$PID/environ $E4/env/prod_environ.bin
chmod 600 $E4/env/prod_environ.bin

rocm-smi --showtemp --showpower --showclocks 2>&1 | head -40 || true

echo "----- STOP PROD $(date -Is) -----"
bash /root/q4-release/stop.sh || true
for i in $(seq 1 60); do
  KFD=$(python3 - <<'PY'
import glob, os
pids=set()
for p in glob.glob('/proc/[0-9]*/fd/*'):
    try:
        t=os.readlink(p)
        if '/dev/kfd' in t or '/dev/dri/renderD' in t:
            pids.add(p.split('/')[2])
    except Exception:
        pass
print(' '.join(sorted(pids)))
PY
)
  if [ -z "$KFD" ]; then echo "all GPU device fds released after ${i}s"; break; fi
  echo "waiting GPU fds: $KFD"
  sleep 1
done
rocm-smi --showmeminfo vram 2>&1 | head -10 || true

echo "----- RUN MICROBENCH $(date -Is) -----"
timeout 1500 python3 $E4/scripts/run_bench_child.py
BRC=$?
echo "microbench exit rc=$BRC at $(date -Is)"

rocm-smi --showtemp --showpower --showclocks 2>&1 | head -40 || true
restore_prod
trap - EXIT INT TERM
echo "===== WINDOW SCRIPT END $(date -Is) ====="
