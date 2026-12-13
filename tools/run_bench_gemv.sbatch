#!/bin/bash
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --gres=dcu:1
#SBATCH -t 00:06:00
#SBATCH -J gemvsk
#SBATCH -o /public/home/ac9nhstknb/q4wt-linear/tools/gemvsk.%j.log
set -e
D=""
for c in /public/software/compiler/dtk-26.04 /public/software/compiler/dtk-26.10 /public/software/compiler/dtk-25.04.4; do
  if [ -f "$c/env.sh" ]; then D="$c"; break; fi
done
echo "DTK=$D  node=$(hostname)"
. "$D/env.sh" >/dev/null 2>&1 || true
cd /public/home/ac9nhstknb/q4wt-linear/tools
./bench_gemv_sk
