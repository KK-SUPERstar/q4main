#!/bin/bash
#SBATCH -J q4-hsaco
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=none
#SBATCH -t 00:40:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/checks_hsaco/slurm-%j.log
#
# Offline gfx936 HSACO/ISA audit. No GPU/DCU is requested (--gres=none), no
# model weights are loaded, no kernel is launched. The probe compiles Triton
# kernels to IR and lowers them through llc on a CPU node.
set -x

module load apps/apptainer/1.3.4
export APPTAINER_TMPDIR=/tmp/atmp-$SLURM_JOB_ID
export APPTAINER_CACHEDIR=$APPTAINER_TMPDIR
mkdir -p "$APPTAINER_TMPDIR"

Q4=/public/home/ac9nhstknb/q4main
DTK=/public/software/compiler/dtk-26.04
VENV=/public/home/ac9nhstknb/qwen4_vllm/venv310
IMG=/public/software/VersionHub/af3/ai4s-af3_dtk25042.sif
SANDBOX=/tmp/q4hsaco-$SLURM_JOB_ID

echo "git_sha=$(git -C $Q4 rev-parse --short HEAD)"
echo "git_head=$(git -C $Q4 rev-parse HEAD)"
echo "node=$(hostname)"

source "$Q4/tools/activate_q4env.sh" >/dev/null 2>&1
set +u
. "$DTK/env.sh" >/dev/null 2>&1
set -u

echo "== one-time sandbox unpack =="
time apptainer build --sandbox "$SANDBOX" "$IMG"

echo "== offline probe inside container =="
apptainer exec \
  --bind "$VENV","$DTK","$Q4","/public/home/ac9nhstknb/.q4lib","/public/home/ac9nhstknb/.q4py" \
  "$SANDBOX" \
  env ROCM_PATH="$DTK" \
      TRITON_HIP_CLANG_PATH="$DTK/llvm/bin/clang" \
      Q4_HSACO_REPORT="$Q4/acceptance/checks_hsaco/hsaco_report.json" \
  "$VENV/bin/python3" "$Q4/acceptance/checks_hsaco/hsaco_probe.py"

rc=$?
echo "probe_rc=$rc"

echo "== cleanup sandbox =="
rm -rf "$SANDBOX" "$APPTAINER_TMPDIR"

echo "== report =="
cat "$Q4/acceptance/checks_hsaco/hsaco_report.json" 2>/dev/null || echo "no report"
exit $rc
