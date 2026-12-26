#!/usr/bin/env bash
# CPU-side build for drop-in bit-exact GEMV Split-K candidate (gfx936).
# Tested binary SHA256: e19cc237cf0081aab2a7f88d6591ab9f4fa08897ba223e9d310afd08a0c702c4
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
nice -n 10 hipcc -O3 --offload-arch=gfx936 -shared -fPIC -std=c++17   gemv_opt_r3.hip -o build/libgemv_opt_r3.so
sha256sum build/libgemv_opt_r3.so
