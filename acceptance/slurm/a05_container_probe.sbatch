#!/bin/bash
#SBATCH -J q4-a05-cntr
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/cntr-%j.out
set -x
module load apps/apptainer/1.3.4
IMG=/public/software/VersionHub/af3/ai4s-af3_dtk25042.sif
export APPTAINER_TMPDIR=$HOME/atmp APPTAINER_CACHEDIR=$HOME/atmp
mkdir -p $APPTAINER_TMPDIR
time apptainer exec --cleanenv $IMG cat /etc/os-release
apptainer exec --cleanenv $IMG bash -lc "ldd --version | head -2; ls /opt | head; ls -d /opt/dtk* /usr/local/dtk* 2>/dev/null; python3 -V"
