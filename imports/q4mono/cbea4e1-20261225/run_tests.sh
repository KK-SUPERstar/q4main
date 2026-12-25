#!/bin/bash
cd /public/home/[REDACTED_USER]/q4prep/mono
PY=/root/private_data/q4-release-dist/q4-release/q4home/qwen4_vllm/venv310/bin/python
nohup $PY -u test_moe_seg2.py > moe2_test.out 2>&1 < /dev/null &
echo launched
