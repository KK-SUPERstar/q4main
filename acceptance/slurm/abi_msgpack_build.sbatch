#!/bin/bash
#SBATCH -J q4-abimsgpack
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --gres=none
#SBATCH -t 00:20:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/abimsgpack-%j.out
#
# DTK 26.04 的 librocblas.so.4 依赖 libmsgpackc.so.2，集群侧未提供：
# 以真实源码构建 msgpack-c 3.3.0（C 库，soname 由上游产生），禁止伪造软链。GPU/DCU=0。
set -u
REPO=/public/home/ac9nhstknb/q4main
SRC=$REPO/vendor/src/msgpack-c-3.3.0.tar.gz
PREFIX=$REPO/libs/msgpack
EV=$REPO/acceptance/reports/evidence/abi-msgpack-${SLURM_JOB_ID}
mkdir -p "$EV" "$PREFIX"
exec > >(tee "$EV/build.out") 2>&1
echo "job=$SLURM_JOB_ID $(date -u +%FT%TZ) gcc=$(gcc -dumpversion) cmake=$(cmake --version|head -1)"
W=/tmp/abimsg-$SLURM_JOB_ID; rm -rf $W; mkdir -p $W
tar xf "$SRC" -C $W || exit 1
cd $W/msgpack-c-3.3.0 || exit 1
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DMSGPACK_BUILD_TESTS=OFF -DMSGPACK_BUILD_EXAMPLES=OFF \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" > cmake.log 2>&1 || { tail -20 cmake.log; exit 1; }
make -j2 > make.log 2>&1 || { tail -30 make.log; exit 1; }
make install > install.log 2>&1 || { tail -20 install.log; exit 1; }
echo "=== artifacts ==="
find "$PREFIX" -name "libmsgpackc*" -o -name "*.so*" | head
echo "=== soname ==="
for f in $(find "$PREFIX" -name "libmsgpackc.so.*[0-9]" | head -1); do readelf -d $f | grep SONAME; sha256sum $f; done
