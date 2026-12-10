#!/bin/bash
#SBATCH -J q4-a09-triton
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 00:40:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/triton-ctn-%j.out
set -x
module load apps/apptainer/1.3.4
export APPTAINER_TMPDIR=/tmp/atmp-$SLURM_JOB_ID
export APPTAINER_CACHEDIR=$APPTAINER_TMPDIR
mkdir -p $APPTAINER_TMPDIR

IMG=/public/software/VersionHub/af3/ai4s-af3_dtk25042.sif
SANDBOX=/tmp/q4img-$SLURM_JOB_ID
VENV=/public/home/ac9nhstknb/qwen4_vllm/venv310
DTK=/public/software/compiler/dtk-26.04
Q4=/public/home/ac9nhstknb/q4main

echo "git_sha=$(git -C $Q4 rev-parse --short HEAD)"
echo "== one-time sandbox unpack =="
time apptainer build --sandbox "$SANDBOX" "$IMG"

source "$Q4/tools/activate_q4env.sh" >/dev/null 2>&1
set +u
. "$DTK/env.sh" >/dev/null 2>&1
set -u

echo "== run probe inside container (no GPU) =="
apptainer exec \
  --bind "$VENV","$Q4","/public/home/ac9nhstknb/.q4lib","/public/home/ac9nhstknb/.q4py","$DTK","$DTK:/opt/dtk" \
  "$SANDBOX" \
  env Q4_TRITON_REPORT="$Q4/acceptance/reports/triton-gfx936-$SLURM_JOB_ID.json" \
      TRITON_HIP_CLANG_PATH="/opt/dtk/aillvm/bin/clang-18" \
      ROCM_PATH="/opt/dtk" \
      LD_LIBRARY_PATH="$DTK/.hyhal/rocm_smi/lib:$LD_LIBRARY_PATH" \
  "$VENV/bin/python3" "$Q4/acceptance/slurm/triton_gfx936_probe.py"

echo "== manual minimal toolchain check =="
cat > /tmp/t.ll <<'LL'
define amdgpu_kernel void @k(ptr %p) {
entry:
  ret void
}
LL
apptainer exec --bind "$VENV","$Q4","/public/home/ac9nhstknb/.q4lib","/public/home/ac9nhstknb/.q4py","$DTK","$DTK:/opt/dtk" \
  "$SANDBOX" env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
  "/opt/dtk/aillvm/bin/clang-18" --target=amdgcn-amd-amdhsa -mcpu=gfx936 -c /tmp/t.ll -o /tmp/t.o 2>&1 | head -5
ls -la /tmp/t.o 2>/dev/null && echo CLANG_OK || echo CLANG_FAIL

echo "== cleanup sandbox =="
rm -rf "$SANDBOX" "$APPTAINER_TMPDIR"
echo "== probe report =="
cat "$Q4/acceptance/reports/triton-gfx936-$SLURM_JOB_ID.json" 2>/dev/null || echo "no report"
