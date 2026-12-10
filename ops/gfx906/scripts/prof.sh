#!/bin/bash
source /public/software/compiler/rocm/dtk-26.10/env.sh
cd /public/home/scnlt6gwid/gfx906_ops || exit 1
mkdir -p results

echo "=== hipprof (binary, json timeline) ==="
timeout 400 hipprof -o hp_moe --output-type 0 ./bin/moe_grouped > results/hipprof.log 2>&1
echo "rc=$?"
ls -l hp_moe* 2>/dev/null | head -5
tail -6 results/hipprof.log

echo "=== rocprof via module python3 ==="
module load python/3.8.10 2>/dev/null || module load apps/python/3.8.10 2>/dev/null
which python3
export PATH=/public/software/compiler/rocm/dtk-26.10/rocprofiler/bin:$PATH
timeout 400 rocprof --stats -o prof_moe.csv ./bin/moe_grouped > results/rocprof.log 2>&1
echo "rc=$?"
tail -8 results/rocprof.log
ls -l prof_moe*.csv 2>/dev/null | head -5
echo "--- stats head ---"
head -10 prof_moe.stats.csv 2>/dev/null
echo DONE
