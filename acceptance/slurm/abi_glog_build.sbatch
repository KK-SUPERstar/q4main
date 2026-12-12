#!/bin/bash
#SBATCH -J q4-abiglog
#SBATCH -p [REDACTED_CLUSTER]
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=none
#SBATCH -t 00:40:00
#SBATCH -o /public/home/ac9nhstknb/q4main/acceptance/reports/abiglog-%j.out
#
# ABI_FREEZE 冻结运行库补齐：以真实源码构建 libglog.so.1（soname 由上游构建系统产生，
# 不是 SONAME 软链伪造）。GPU/DCU=0，纯 CPU 编译。
set -u
REPO=/public/home/ac9nhstknb/q4main
SRC=$REPO/vendor/src/glog-0.6.0.tar.gz
PREFIX=$REPO/libs/glog1
EV=$REPO/acceptance/reports/evidence/abi-glog-${SLURM_JOB_ID}
mkdir -p "$EV" "$PREFIX"
exec > >(tee "$EV/build.out") 2>&1

echo "=== ABI glog build ==="
echo "job=$SLURM_JOB_ID host=$(hostname) date=$(date -u +%FT%TZ)"
echo "compiler: $(gcc --version | head -1)"
echo "cmake: $(cmake --version | head -1)"
echo "src_sha256: $(sha256sum $SRC | cut -d' ' -f1)"

W=/tmp/abiglog-$SLURM_JOB_ID
rm -rf "$W"; mkdir -p "$W"
tar xf "$SRC" -C "$W" || exit 1
cd "$W"/glog-0.6.0 || exit 1
mkdir build && cd build
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DWITH_GFLAGS=OFF \
  -DWITH_UNWIND=OFF \
  -DWITH_TLS=ON \
  -DBUILD_TESTING=OFF \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" > cmake.log 2>&1 || { tail -20 cmake.log; exit 1; }
make -j4 > make.log 2>&1 || { tail -30 make.log; exit 1; }
make install > install.log 2>&1 || { tail -20 install.log; exit 1; }

echo
echo "=== installed artifacts ==="
ls -l "$PREFIX"/lib
echo
echo "=== soname (must be libglog.so.1 by upstream build, not a hand-made link) ==="
readelf -d "$PREFIX"/lib/libglog.so.1.0.0 | grep -E "SONAME|NEEDED"
echo
echo "=== GLIBCXX / GLIBC requirement ceiling ==="
strings "$PREFIX"/lib/libglog.so.1.0.0 | grep -oE 'GLIBCXX_[0-9.]+' | sort -V | uniq | tail -2
strings "$PREFIX"/lib/libglog.so.1.0.0 | grep -oE 'GLIBC_[0-9.]+' | sort -V | uniq | tail -2
echo
echo "=== exported glog symbols ==="
nm -D --defined-only "$PREFIX"/lib/libglog.so.1.0.0 | wc -l
echo
echo "=== sha256 ==="
sha256sum "$PREFIX"/lib/libglog.so.1.0.0 | tee "$PREFIX/SHA256SUMS"
echo "=== done ==="
date -u +%FT%TZ
