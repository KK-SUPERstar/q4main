#!/usr/bin/env bash
# 用法: gen_weights_sha256.sh <model_dir> [out=SHA256SUMS]
set -euo pipefail
DIR="${1:?usage: gen_weights_sha256.sh <model_dir> [out]}"
OUT="${2:-SHA256SUMS}"
cd "$DIR"
find . -maxdepth 1 -type f \( -name '*.safetensors' -o -name '*.json' -o -name '*.txt' -o -name '*.model' \) \
  -print0 | sort -z | xargs -0 sha256sum > "$OUT"
echo "[sha256] files=$(wc -l < "$OUT") out=$DIR/$OUT"
