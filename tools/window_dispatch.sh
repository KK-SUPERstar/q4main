#!/bin/bash
# M2/M3 窗口流量：gap0(120s) -> M2 段 -> gap1(90s) -> M3 段 -> 停服务。
# kernel 时间轴按 >60s 空档切窗：窗口A=M2 段，窗口B=M3 段。
cd /root/private_data/q4main
PY=/root/private_data/qwen4_vllm/venv310/bin/python
echo "WINDOW_SCRIPT_START $(date +%s)"
sleep 120
echo "M2_START $(date +%s)"
$PY tools/bench_agg_r11.py --m 2 --n 256 --rounds 3 --out /root/private_data/q4tmp/disp_m2.json 2>&1 | grep -E "median_agg" 
cp /root/private_data/q4tmp/splitk_stats.json /root/private_data/q4tmp/splitk_stats_m2.json 2>/dev/null || echo "no stats yet"
echo "M2_END $(date +%s)"
sleep 90
echo "M3_START $(date +%s)"
$PY tools/bench_agg_r11.py --m 3 --n 256 --rounds 3 --out /root/private_data/q4tmp/disp_m3.json 2>&1 | grep -E "median_agg"
cp /root/private_data/q4tmp/splitk_stats.json /root/private_data/q4tmp/splitk_stats_m3.json 2>/dev/null || echo "no stats yet"
echo "M3_END $(date +%s)"
sleep 30
for p in $(ps -eo pid,comm | awk '/VLLM::/{print $1}'); do kill -9 $p 2>/dev/null; done
for p in $(ps -eo pid,args | grep -E "vllm serve|serve_prof" | grep -v grep | awk '{print $1}'); do kill -9 $p 2>/dev/null; done
echo "WINDOW_SCRIPT_DONE $(date +%s)"
