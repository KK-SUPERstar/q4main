#!/bin/bash
# build_ops.sh - reproducible build of q4 operator libraries
# usage: ./build_ops.sh [gfx906|gfx928|gfx936|multi] [outdir]
# gfx936 增强：间接索引 MoE（q4_moe_bf16_grouped_indirect.hip 与基础内核同库编译）
set -e

TARGET="${1:-gfx936}"
OUT="${2:-/public/home/scnlt6gwid/q4main/release/lib_${TARGET}}"

DTK=""
for c in /public/software/compiler/dtk-26.04 \
         /public/software/compiler/dtk-26.10 \
         /public/software/compiler/dtk-25.04.4 ; do
  if [ -f "$c/env.sh" ]; then DTK="$c"; break; fi
done
if [ -z "$DTK" ]; then echo "FATAL: no DTK found"; exit 1; fi

set +eu
. "$DTK/env.sh" >/dev/null 2>&1 || true
set -e

SRC=/public/home/scnlt6gwid/q4main/ops/gfx906/src/lib
cd "$SRC"
mkdir -p "$OUT"

case "$TARGET" in
  gfx906) ARCH="--offload-arch=gfx906" ;;
  gfx928) ARCH="--offload-arch=gfx928" ;;
  gfx936) ARCH="--offload-arch=gfx936" ;;
  multi)  ARCH="--offload-arch=gfx906 --offload-arch=gfx928 --offload-arch=gfx936" ;;
  *) echo "bad target: $TARGET"; exit 2 ;;
esac

FLAGS="-O3 -std=c++17 -fPIC -shared -I. -I../gemv -I../moe -I../gdn"

build_one() {
  s="$1"; o="$2"
  echo "[build] $s -> $OUT/$o  target=$TARGET"
  if hipcc $ARCH $FLAGS -o "$OUT/$o" "$s" 2> "$OUT/.$o.log"; then
    return 0
  fi
  echo "  BUILD_FAILED"
  grep -E "error:" "$OUT/.$o.log" 2>/dev/null | head -8 || true
  return 1
}

rc=0
build_one q4gemv_api.hip libq4gemv.so || rc=1
build_one q4moe_api.hip  libq4moe.so  || rc=1
build_one q4gdn_api.hip  libq4gdn.so  || rc=1
if [ "$TARGET" = "gfx936" ]; then
  # gfx936 专属：基础 + 间接索引增强同库编译（源在 ops/gfx936/lib/）
  G936=/public/home/scnlt6gwid/q4main/ops/gfx936/lib
  if hipcc $ARCH -O3 -std=c++17 -fPIC -shared -I"$G936" \
      -o "$OUT/libq4moe_bf16.so" \
      "$G936/q4_moe_bf16_grouped.hip" "$G936/q4_moe_bf16_grouped_indirect.hip" \
      2> "$OUT/.libq4moe_bf16.log"; then
    echo "[build-gfx936] libq4moe_bf16.so OK"
  else
    echo "  BUILD_FAILED libq4moe_bf16"
    grep -E "error:" "$OUT/.libq4moe_bf16.log" 2>/dev/null | head -8 || true
    rc=1
  fi
fi
exit $rc