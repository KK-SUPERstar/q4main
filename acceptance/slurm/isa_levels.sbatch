#!/bin/bash
#SBATCH -J q4-isa-levels
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=none
#SBATCH -t 00:25:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/isa-levels-%j.out
#
# ISA compile-level audit (-O0/-O2/-O3) + architecture isolation static scan.
# CPU-only offline job: no GPU/DCU requested, no weights loaded.
set -e
source tools/activate_q4env.sh
cd /public/home/ac9nhstknb/q4main

echo "git_sha=$(git rev-parse --short HEAD)"
WORK=$HOME/q4work/isa-levels-$SLURM_JOB_ID
mkdir -p "$WORK"

# Static architecture-isolation scan (read-only, fast).
PYTHONPATH=$PWD:$Q4SP:$PWD/acceptance $Q4PY \
    acceptance/checks_isa/arch_isolation_scan.py \
    acceptance/checks_isa/arch_isolation_findings.json

# Two-stage offline compile: IR @ -O3, llc re-rolled at -O0/-O2/-O3.
PYTHONPATH=$PWD:$Q4SP:$PWD/acceptance $Q4PY \
    acceptance/checks_isa/isa_levels.py "$WORK" \
    acceptance/checks_isa/isa_levels.json

echo "== isa_levels.json =="
cat acceptance/checks_isa/isa_levels.json
echo
echo "== isolation summary =="
$Q4PY -c "import json;print(json.dumps(json.load(open('acceptance/checks_isa/arch_isolation_findings.json'))['summary'],indent=1,ensure_ascii=False))"
