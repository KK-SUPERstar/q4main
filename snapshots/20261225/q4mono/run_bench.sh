#!/bin/bash
R=/root/private_data/q4-release-dist/q4-release
cd $R
Q4_RUNS=/public/home/[REDACTED_USER]/q4prep/runs Q4_PORT=8117 nohup ./bench.sh --verify next_v1 256 > /public/home/[REDACTED_USER]/q4prep/bench_next_v1.out 2>&1 < /dev/null &
echo $! > /public/home/[REDACTED_USER]/q4prep/bench_next_v1.pid
echo bench_launched
