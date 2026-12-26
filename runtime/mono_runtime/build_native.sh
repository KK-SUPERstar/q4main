#!/usr/bin/env bash
# Build native Mono Runtime v1 libraries from the branch source.
# Usage: build_native.sh [output_dir]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
NATIVE="$HERE/native"
OUT="${1:-$NATIVE/build}"
HIPCC="${HIPCC:-${ROCM_PATH:-/opt/dtk}/bin/hipcc}"
mkdir -p "$OUT"
COMMON=(-O3 --offload-arch="${Q4_OFFLOAD_ARCH:-gfx936}" -shared -fPIC "-I$NATIVE")

build() {
  local src="$1" dst="$2" log="$3"
  echo "[build] $src -> $dst"
  "$HIPCC" "${COMMON[@]}" "$NATIVE/$src" -o "$OUT/$dst" > "$OUT/$log" 2>&1
}

build qsa_prepare.hip libq4qsa_prepare.so prepare.log
build qsa_indexer.hip libq4qsa_indexer.so indexer.log
build qsa_core_tail.hip libq4qsa_core_tail.so core_tail.log
build mono_target_layer.hip libq4targetlayer.so target_layer_compile.log
build qsa_hc_prep_fused.hip libq4fused_qsa_hc_prep.so fused_qsa_hc_prep_compile.log

(
  cd "$OUT"
  sha256sum ./*.so > build_sha256.txt
)
echo "[build] done: $OUT"
cat "$OUT/build_sha256.txt"