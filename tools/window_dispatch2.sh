#!/bin/bash
# M2/M3 窗口流量 v2：流量缩小，结束后 SIGTERM 优雅停，让 hipprof flush db。
cd /root/private_data/q4main
PY=/root/private_data/qwen4_vllm/venv310/bin/python
echo "W2_START $(date +%s)"
sleep 150
echo "M2_START $(date +%s)"
$PY tools/bench_agg_r11.py --m 2 --n 128 --rounds 2 --out /root/private_data/q4tmp/disp2_m2.json > /dev/null 2>&1
cp /root/private_data/q4tmp/splitk_stats.json /root/private_data/q4tmp/splitk_stats2_m2.json
echo "M2_END $(date +%s)"
sleep 60
echo "M3_START $(date +%s)"
$PY tools/bench_agg_r11.py --m 3 --n 128 --rounds 2 --out /root/private_data/q4tmp/disp2_m3.json > /dev/null 2>&1
cp /root/private_data/q4tmp/splitk_stats.json /root/private_data/q4tmp/splitk_stats2_m3.json
echo "M3_END $(date +%s)"
sleep 20
# 优雅停：SIGTERM APIServer 主进程，hipprof 随 app 退出而 flush
APIPID=$(ps -eo pid,args | grep "vllm serve model_qwen4_exp" | grep -v grep | awk '{print $1}' | head -1)
[ -n "$APIPID" ] && kill -TERM $APIPID
echo "TERM_SENT $APIPID $(date +%s)"
for i in $(seq 1 36); do
  alive=$(ps -p $APIPID -o pid= 2>/dev/null)
  [ -z "$alive" ] && break
  sleep 10
done
# 若仍存活则强制
alive=$(ps -p $APIPID -o pid= 2>/dev/null)
[ -n "$alive" ] && kill -9 $APIPID
echo "W2_DONE $(date +%s)"
