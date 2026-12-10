#!/bin/bash
#SBATCH -J q4-a06-diag
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH -t 00:25:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/a06-diag-%j.out
# CPU-only diagnostic: compiles and disassembles one source for gfx936.
# No GPU/DCU is requested and no model weight is loaded.
set -e
source tools/activate_q4env.sh
cd /public/home/ac9nhstknb/q4main
SHA=$(git rev-parse --short HEAD)
echo "git_sha=$SHA"
REL="${1:-gemm/gemm_dumma.hip}"
VAR="${2:-baseline}"
WORK="$HOME/q4work/a06-diag-$SLURM_JOB_ID"
mkdir -p "$WORK"
PYTHONPATH=$PWD:$Q4SP:$PWD/acceptance $Q4PY acceptance/checks_a06/diag_dumma.py \
  "$REL" "$VAR" "$WORK" > acceptance/reports/a06-diag-$SLURM_JOB_ID.json
echo "== diag exit=$? =="
