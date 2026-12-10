#!/bin/bash
#SBATCH -J q4-c01-regress
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gres=none
#SBATCH -t 01:00:00
#
# C01 full regression + C02 concurrency/stress/injection + evidence capture.
# CPU-only: no DCU, no model weights, no port [REDACTED_PORT].
# One job owns the whole C01/C02 regression pass.

set -u
cd /public/home/ac9nhstknb/q4main

# --- environment -----------------------------------------------------------
source tools/activate_q4env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD:$Q4SP:$PWD/acceptance
export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER=1

CHK=acceptance/checks_c01
mkdir -p $CHK

echo "===== C01 full regression ====="
echo "SLURM_JOB_ID=$SLURM_JOB_ID"
echo "node=$(hostname)"
echo "nproc=$(nproc)"
echo "HEAD=$(git rev-parse --short HEAD)"
echo "HEAD_FULL=$(git rev-parse HEAD)"
echo "glibc=$(ldd --version | head -1)"
date

# --- run driver under /usr/bin/time -v for CPU utilization evidence -------
/usr/bin/time -v $Q4PY $CHK/run_c01.py > $CHK/c01_driver.log 2> $CHK/c01_time.err
DRIVER_RC=$?
echo "driver rc=$DRIVER_RC"

echo "----- /usr/bin/time -v summary -----"
grep -E 'Elapsed|Maximum resident|Percent of CPU|User time|System time' $CHK/c01_time.err || true

echo "----- run_summary.json -----"
cat $CHK/run_summary.json || true

# --- Slurm accounting readback --------------------------------------------
echo "===== sacct readback ====="
sacct -j $SLURM_JOB_ID --format=JobID,Partition,AllocCPUS,Elapsed,State,ExitCode,TotalCPU,MaxRSS

exit $DRIVER_RC
