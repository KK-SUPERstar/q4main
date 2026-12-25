#!/bin/bash
kill -9 57645 2>/dev/null
pkill -9 -f test_gdn_seg1m.py 2>/dev/null
cd /public/home/[REDACTED_USER]/q4prep/mono
nohup /root/private_data/q4-release-dist/q4-release/q4home/qwen4_vllm/venv310/bin/python -u test_gdn_seg1m.py > m3_test.out 2>&1 < /dev/null &
echo $! > m3.pid
echo launched
