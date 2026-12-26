#!/bin/bash
# Window 5: Round-3 GEMV microbench + MoE phase profile + full-model GEMV candidate gates
# + automatic baseline production restore and post-restore A2 baseline check.
ulimit -c 0
E4=/root/q4-release/evidence/20261226_moe_gemv_p0
FML=/root/q4-release/evidence/20261226_full_model_layer_entry
HG=/root/q4-release/evidence/20261226_hostar_guard
Q4=/root/q4-release
REF=$FML/results/A1_baseline_256.json
BENCH=/root/q4-release/app/tools/q4acc/bench_tpot_dist.py
LOG=$E4/logs/window5_master.log
exec >> "$LOG" 2>&1
echo "===== WINDOW5 START $(date -Is) ====="

# Phase 0: preflight BEFORE touching production or installing trap
for f in \
  $E4/build/libgemv_opt_r3.so \
  $E4/build/libmoe_prof.so \
  $E4/scripts/bench_r3.py \
  $E4/scripts/run_bench_r3_child.py \
  $E4/scripts/choose_r3.py \
  $E4/scripts/start_cand_gemv.py \
  $E4/scripts/bench_moe_gemv.py \
  $FML/tools/start_prod_from_snapshot.py \
  $REF $BENCH $HG/scripts/gate_sweep.py $HG/scripts/cross_request_candidate.py; do
  if [ ! -r "$f" ]; then echo "PREFLIGHT FAIL missing $f"; exit 9; fi
done
echo "preflight files OK"

for i in $(seq 1 80); do
  H=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8117/health || true)
  PID=$(cat $Q4/runs/server.pid 2>/dev/null || true)
  if [ "$H" = "200" ] && [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
    echo "baseline prod healthy pid=$PID (wait iter $i)"
    break
  fi
  if [ "$i" = "80" ]; then echo "prod not healthy within wait window; aborting WITHOUT touching prod"; exit 3; fi
  sleep 15
done

count_gpu_fds() {
  python3 -c '
import glob, os
s=set()
for p in glob.glob("/proc/[0-9]*/fd/*"):
    try:
        t=os.readlink(p)
        if "/dev/kfd" in t or "/dev/dri/renderD" in t: s.add(p)
    except Exception: pass
print(len(s))
'
}

RESTORED=0
restore_prod() {
  if [ "$RESTORED" = "1" ]; then return; fi
  RESTORED=1
  echo "----- RESTORE PROD $(date -Is) -----"
  export Q4_RUNS=$Q4/runs
  bash $Q4/stop.sh || true
  for i in $(seq 1 60); do
    n=$(count_gpu_fds)
    [ "$n" = "0" ] && break
    sleep 1
  done
  cd /root/q4-release
  local attempt ok j H
  for attempt in 1 2; do
    echo "restore attempt $attempt $(date -Is)"
    setsid nohup python3 $FML/tools/start_prod_from_snapshot.py > $E4/logs/prod_restore_w5_$attempt.out 2>&1 < /dev/null &
    ok=0
    for j in $(seq 1 110); do
      sleep 15
      H=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8117/health || true)
      if [ "$H" = "200" ]; then ok=1; echo "prod restored health=200 after $((j*15))s"; break; fi
      if [ $((j % 8)) = 0 ]; then echo "restore still loading: $(tail -c 300 $Q4/runs/server.log | tr '\r' '\n' | tail -2)"; fi
    done
    if [ "$ok" = "1" ]; then
      printf '{"restored_ok": true, "attempt": %s, "time": "%s"}\n' "$attempt" "$(date -Is)" > $E4/results/w5_restore_status.json
      Q4_PORT=8117 python3 $BENCH --tag post_w5_base_A2 --out $E4/results/post_w5_base_A2.json --n 256 --reference $REF --strict || true
      return 0
    fi
    bash $Q4/stop.sh || true
    sleep 5
  done
  printf '{"restored_ok": false, "time": "%s"}\n' "$(date -Is)" > $E4/results/w5_restore_status.json
  return 1
}
trap restore_prod EXIT INT TERM

mkdir -p $E4/results/full_w5 $E4/results/full_w5/xreq

PPID_S=$(cat $Q4/runs/server.pid)
cp /proc/$PPID_S/environ $E4/env/prod_environ.bin

echo "----- STOP PROD FOR W5 $(date -Is) -----"
export Q4_RUNS=$Q4/runs
bash $Q4/stop.sh
for i in $(seq 1 30); do
  KFD=$(count_gpu_fds)
  [ "$KFD" = "0" ] && { echo "GPU fds released after ${i}s"; break; }
  sleep 1
done

echo "----- RUN R3 MICROBENCH $(date -Is) -----"
timeout 600 python3 $E4/scripts/run_bench_r3_child.py
BRC=$?
echo "r3 microbench rc=$BRC $(date -Is)"

python3 $E4/scripts/choose_r3.py
CRC=$?
echo "choose_r3 rc=$CRC"
if [ "$CRC" != "0" ]; then
  echo "microbench/choice gate failed; skipping full-model candidate and restoring prod now"
  exit 12
fi

echo "----- START CANDIDATE FULL MODEL SERVICE $(date -Is) -----"
cd $Q4
setsid nohup python3 $E4/scripts/start_cand_gemv.py > $E4/logs/cand_gemv_start.out 2>&1 < /dev/null &
sleep 45
COK=0
for j in $(seq 1 120); do
  H=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8117/health || true)
  if [ "$H" = "200" ]; then COK=1; echo "candidate health=200 after ~$((45+j*15))s"; break; fi
  CPID=$(cat $Q4/runs/server.pid 2>/dev/null || true)
  if [ -n "$CPID" ] && ! kill -0 "$CPID" 2>/dev/null; then
    sleep 10
    CPID2=$(cat $Q4/runs/server.pid 2>/dev/null || true)
    if [ "$CPID2" = "$CPID" ] && ! kill -0 "$CPID2" 2>/dev/null; then
      echo "candidate main pid died; tail server.log:"; tail -40 $Q4/runs/server.log || true
      exit 20
    fi
  fi
  if [ $((j % 8)) = 0 ]; then echo "candidate loading: $(tail -c 300 $Q4/runs/server.log | tr '\r' '\n' | tail -2)"; fi
  sleep 15
done

if [ "$COK" != "1" ]; then
  echo "candidate failed to become healthy in time; restoring prod"
  exit 21
fi

{
  echo "=== gemv_opt_r3 first-call log lines in server.log ==="
  grep -a "gemv_opt_r3" $Q4/runs/server.log || true
  echo "=== worker maps grep ==="
  for wp in $(pgrep -f "VLLM::Worker_TP" || true); do
    cnt=$(grep -c 'libgemv_opt_r3.so' /proc/$wp/maps 2>/dev/null || true)
    echo "worker pid=$wp: $cnt mappings of r3 lib"
    grep 'libgemv_opt_r3.so' /proc/$wp/maps 2>/dev/null | head -2 || true
  done
} > $E4/results/full_w5/cand_maps_evidence.txt 2>&1
cat $E4/results/full_w5/cand_maps_evidence.txt

echo "----- FULL MODEL GATES $(date -Is) -----"
Q4_PORT=8117 python3 $BENCH --tag cand_gemv_b1 --out $E4/results/full_w5/cand_B1.json --n 256 --reference $REF --strict || echo "B1 non-zero rc=$?"
Q4_PORT=8117 python3 $BENCH --tag cand_gemv_b2 --out $E4/results/full_w5/cand_B2.json --n 256 --reference $REF --strict || echo "B2 non-zero rc=$?"
python3 $HG/scripts/gate_sweep.py --url http://127.0.0.1:8117 --reference $REF --out $E4/results/full_w5/gate_sweep.json || echo "gate_sweep rc=$?"
cp $HG/scripts/cross_request_candidate.py $E4/results/full_w5/xreq/cross_request_candidate.py
Q4_URL=http://127.0.0.1:8117 python3 $E4/results/full_w5/xreq/cross_request_candidate.py > $E4/results/full_w5/xreq_stdout.log 2>&1 || echo "xreq rc=$?"

python3 $E4/scripts/summarize_w5.py || true

echo "----- EXITING TO TRIGGER AUTO RESTORE $(date -Is) -----"
exit 0
