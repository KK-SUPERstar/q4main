#!/usr/bin/env bash
# Build opt-in HIP candidates in an isolated directory on a CPU-only build node.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-"$HOME/q4tmp/hip_candidates_20261214"}
hipcc=${Q4_HIPCC:-/opt/dtk/bin/hipcc}
mkdir -p "$out"

"$hipcc" --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared \
  -o "$out/libq4hc_gemv.so" "$repo/ops/gfx936/lib/q4_hc_gemv.hip"
"$hipcc" --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared \
  -o "$out/libq4moe_bf16.so" "$repo/ops/gfx936/lib/q4_moe_bf16_grouped_indirect.hip"
"$hipcc" --offload-arch=gfx936 -O3 -std=c++17 -fPIC -shared \
  -o "$out/libq4gdncs.so" "$repo/ops/gfx936/lib/q4_gdn_conv_scan.hip"

sha256sum "$out/libq4hc_gemv.so" "$out/libq4moe_bf16.so" "$out/libq4gdncs.so"
