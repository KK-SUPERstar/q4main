#!/bin/bash
# Reproducible build of the frozen L15 gfx936 split-layer library.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/build/libq4layersplit_optl15.so}"
mkdir -p "$(dirname "$OUT")"
/opt/dtk/bin/hipcc -O3 --offload-arch=gfx936 -shared -fPIC \
  -I"$ROOT/src" "$ROOT/src/mono_layer_split.hip" -o "$OUT"
sha256sum "$OUT"
echo "expected L15 sha256: 5883654cc5a2347da9aa67591052837f054fe86550e912132ec9ff739cf9d216"
