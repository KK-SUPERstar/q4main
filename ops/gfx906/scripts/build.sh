#!/bin/bash
# Build gfx906 ops. Run on login node is fine (cross-compile, no card needed).
set -e
DTK="${DTK:-/public/software/compiler/rocm/dtk-26.10}"
source "$DTK/env.sh"
cd "$(dirname "$0")"
mkdir -p bin results
TARGET="${TARGET:-gfx906}"
echo "[env] DTK=$DTK"
hipcc --version | head -2
for src in bench/*.hip; do
  out="bin/$(basename "${src%.hip}")"
  echo "[build] $src -> $out (arch=$TARGET)"
  hipcc --offload-arch="$TARGET" -O3 -std=c++17 -o "$out" "$src"
done
echo BUILD_OK
ls -l bin
